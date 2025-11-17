import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import random
from tqdm import tqdm
import json
import glob
from PIL import Image
import sys

# 设置随机种子保证可重复性
tf.random.set_seed(42)
np.random.seed(42)
random.seed(42)

print("TensorFlow version:", tf.__version__)

def read_image_correctly(image_path):
    """
    正确读取包含中文路径的图像
    """
    try:
        # 方法1: 使用PIL读取，避免OpenCV的中文路径问题
        pil_img = Image.open(image_path)
        pil_img = pil_img.convert('L')  # 转换为灰度
        img = np.array(pil_img)
        return img
    except Exception as e:
        print(f"PIL读取失败 {image_path}: {e}")
        try:
            # 方法2: 使用二进制读取和cv2.imdecode
            with open(image_path, 'rb') as f:
                img_array = np.frombuffer(f.read(), dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
            return img
        except Exception as e2:
            print(f"OpenCV读取也失败 {image_path}: {e2}")
            return None

def save_image_correctly(image, save_path):
    """
    正确保存图像到中文路径
    """
    try:
        # 使用PIL保存，避免中文路径问题
        pil_img = Image.fromarray(image)
        pil_img.save(save_path)
        return True
    except Exception as e:
        print(f"PIL保存失败 {save_path}: {e}")
        try:
            # 方法2: 使用cv2.imencode
            success, encoded_img = cv2.imencode('.png', image)
            if success:
                with open(save_path, 'wb') as f:
                    encoded_img.tofile(f)
                return True
            return False
        except Exception as e2:
            print(f"OpenCV保存也失败 {save_path}: {e2}")
            return False

class DataAugmentor:
    def __init__(self):
        pass
    
    def rotate_image(self, image, angle_range=(-15, 15)):
        """旋转图像"""
        angle = np.random.uniform(angle_range[0], angle_range[1])
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height), 
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return rotated
    
    def shear_image(self, image, shear_range=(-0.2, 0.2)):
        """剪切变换"""
        shear = np.random.uniform(shear_range[0], shear_range[1])
        height, width = image.shape[:2]
        shear_matrix = np.float32([[1, shear, 0], [0, 1, 0]])
        sheared = cv2.warpAffine(image, shear_matrix, (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return sheared
    
    def scale_image(self, image, scale_range=(0.8, 1.2)):
        """缩放图像"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        height, width = image.shape[:2]
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        scaled = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        if scale < 1.0:
            # 填充
            pad_x = (width - new_width) // 2
            pad_y = (height - new_height) // 2
            padded = np.zeros_like(image)
            padded[pad_y:pad_y+new_height, pad_x:pad_x+new_width] = scaled
            return padded
        else:
            # 裁剪
            start_x = (new_width - width) // 2
            start_y = (new_height - height) // 2
            return scaled[start_y:start_y+height, start_x:start_x+width]
    
    def add_noise(self, image, noise_factor=0.05):
        """添加噪声"""
        noise = np.random.normal(0, noise_factor, image.shape)
        noisy_image = image + noise
        return np.clip(noisy_image, 0, 1)
    
    def shift_image(self, image, shift_range=(-0.1, 0.1)):
        """平移图像"""
        height, width = image.shape[:2]
        shift_x = int(np.random.uniform(shift_range[0], shift_range[1]) * width)
        shift_y = int(np.random.uniform(shift_range[0], shift_range[1]) * height)
        
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        shifted = cv2.warpAffine(image, translation_matrix, (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return shifted
    
    def blur_image(self, image, kernel_size=3):
        """模糊图像"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def adjust_brightness(self, image, factor_range=(0.7, 1.3)):
        """调整亮度"""
        factor = np.random.uniform(factor_range[0], factor_range[1])
        return np.clip(image * factor, 0, 1)
    
    def augment_image(self, image, num_augmentations=5):
        """对单张图像进行多种增强"""
        augmented_images = [image]
        
        for _ in range(num_augmentations):
            aug_image = image.copy()
            
            # 随机选择增强技术
            augmentations = [
                (self.rotate_image, 0.7),
                (self.shear_image, 0.7),
                (self.scale_image, 0.7),
                (self.shift_image, 0.7),
                (self.add_noise, 0.5),
                (self.blur_image, 0.4),
                (self.adjust_brightness, 0.6)
            ]
            
            for aug_func, prob in augmentations:
                if np.random.random() < prob:
                    if aug_func == self.blur_image:
                        aug_image = aug_func(aug_image, random.choice([3, 5]))
                    else:
                        aug_image = aug_func(aug_image)
            
            augmented_images.append(aug_image)
        
        return augmented_images

def load_character_data(data_dir, target_samples_per_class=200, img_size=64, max_folders=100):
    """
    加载汉字数据并进行增强
    从每个数字文件夹中读取前20个文件，生成200张增强图像
    """
    augmentor = DataAugmentor()
    X_train_augmented = []
    y_train_augmented = []
    X_test = []
    y_test = []
    
    if not os.path.exists(data_dir):
        print(f"数据目录 {data_dir} 不存在!")
        return None, None, None, None, 0
    
    # 获取所有数字文件夹
    items = os.listdir(data_dir)
    digit_folders = [f for f in items if os.path.isdir(os.path.join(data_dir, f)) and f.isdigit()]
    digit_folders = sorted(digit_folders, key=lambda x: int(x))
    
    # 限制处理的文件夹数量，避免内存不足
    if max_folders > 0:
        digit_folders = digit_folders[:max_folders]
    
    print(f"找到 {len(digit_folders)} 个数字文件夹，处理前 {len(digit_folders)} 个")
    
    # 创建输出目录
    output_dir = "augmented_characters"
    os.makedirs(output_dir, exist_ok=True)
    
    character_to_label = {}
    current_label = 0
    successful_folders = 0
    
    for digit_folder in tqdm(digit_folders, desc="处理汉字文件夹"):
        digit_path = os.path.join(data_dir, digit_folder)
        
        # 获取该文件夹中的所有图像文件
        image_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
            pattern = os.path.join(digit_path, ext)
            image_files.extend(glob.glob(pattern))
        
        # 按文件名排序
        image_files = sorted(image_files)
        
        if len(image_files) < 25:  # 需要至少25个文件（20训练 + 5测试）
            print(f"\n警告: 文件夹 {digit_folder} 只有 {len(image_files)} 个文件，需要至少25个，跳过...")
            continue
        
        # 取前20个文件作为训练，21-25作为测试
        train_files = image_files[:20]
        test_files = image_files[20:25]
        
        # 从文件名中提取汉字
        char_name = None
        for img_file in train_files:
            filename = os.path.basename(img_file)
            
            # 移除文件扩展名
            filename_without_ext = os.path.splitext(filename)[0]
            
            # 尝试不同的分隔符提取汉字
            if '_' in filename_without_ext:
                potential_char = filename_without_ext.split('_')[0]
            elif '-' in filename_without_ext:
                potential_char = filename_without_ext.split('-')[0]
            else:
                # 如果没有分隔符，取第一个字符
                potential_char = filename_without_ext[0]
            
            # 检查是否是有效的汉字（Unicode范围）
            if len(potential_char) == 1 and '\u4e00' <= potential_char <= '\u9fff':
                char_name = potential_char
                break
        
        # 如果无法提取汉字，使用文件夹名称
        if char_name is None:
            char_name = f"char_{digit_folder}"
            print(f"\n无法从文件名提取汉字，使用默认名称: {char_name}")
        else:
            print(f"\n提取到汉字: '{char_name}'")
        
        character_to_label[char_name] = current_label
        
        # 创建汉字输出目录
        char_output_dir = os.path.join(output_dir, char_name)
        os.makedirs(char_output_dir, exist_ok=True)
        
        # 加载训练样本
        train_images = []
        for img_file in train_files:
            img = read_image_correctly(img_file)
            if img is not None:
                # 调整图像大小
                img = cv2.resize(img, (img_size, img_size))
                img = img.astype(np.float32) / 255.0
                train_images.append(img)
        
        print(f"文件夹 {digit_folder}: 成功加载 {len(train_images)}/{len(train_files)} 个训练图像")
        
        if len(train_images) == 0:
            print(f"错误: 没有可用的训练图像，跳过文件夹 {digit_folder}")
            continue
        
        # 计算每个图像需要增强的数量
        num_augmentations = max(1, (target_samples_per_class - len(train_images)) // len(train_images))
        print(f"每个原始图像生成 {num_augmentations} 个增强版本")
        
        # 增强训练数据
        augmented_train = []
        aug_count = 0
        
        for i, img in enumerate(train_images):
            augmented_imgs = augmentor.augment_image(img, num_augmentations)
            
            # 保存增强后的图像
            for j, aug_img in enumerate(augmented_imgs):
                if aug_count < target_samples_per_class:
                    # 转换为0-255范围保存
                    save_img = (aug_img * 255).astype(np.uint8)
                    save_path = os.path.join(char_output_dir, f"{char_name}_{aug_count:03d}.png")
                    
                    # 使用正确的方法保存图像
                    if save_image_correctly(save_img, save_path):
                        augmented_train.append(aug_img)
                        aug_count += 1
                    else:
                        print(f"警告: 无法保存图像 {save_path}")
        
        # 如果还不够，继续增强直到达到目标数量
        while len(augmented_train) < target_samples_per_class:
            extra_img = random.choice(train_images)
            extra_aug = augmentor.augment_image(extra_img, 1)[0]
            
            save_img = (extra_aug * 255).astype(np.uint8)
            save_path = os.path.join(char_output_dir, f"{char_name}_{len(augmented_train):03d}.png")
            
            # 使用正确的方法保存图像
            if save_image_correctly(save_img, save_path):
                augmented_train.append(extra_aug)
            else:
                print(f"警告: 无法保存额外图像 {save_path}")
                break
        
        # 添加到训练数据
        X_train_augmented.extend(augmented_train)
        y_train_augmented.extend([current_label] * len(augmented_train))
        
        # 加载测试数据
        test_count = 0
        for img_file in test_files:
            img = read_image_correctly(img_file)
            if img is not None:
                img = cv2.resize(img, (img_size, img_size))
                img = img.astype(np.float32) / 255.0
                X_test.append(img)
                y_test.append(current_label)
                test_count += 1
        
        print(f"汉字 '{char_name}': 生成 {len(augmented_train)} 张训练图像, {test_count} 张测试图像")
        
        current_label += 1
        successful_folders += 1
    
    if successful_folders == 0:
        print("错误: 没有成功处理任何文件夹!")
        return None, None, None, None, 0
    
    # 转换为numpy数组
    X_train_augmented = np.array(X_train_augmented).reshape(-1, img_size, img_size, 1)
    X_test = np.array(X_test).reshape(-1, img_size, img_size, 1)
    y_train_augmented = np.array(y_train_augmented)
    y_test = np.array(y_test)
    
    num_classes = len(character_to_label)
    
    print(f"\n数据增强完成!")
    print(f"成功处理 {successful_folders} 个文件夹")
    print(f"增强后的训练集: {X_train_augmented.shape}")
    print(f"测试集: {X_test.shape}")
    print(f"汉字类别数: {num_classes}")
    print(f"输出目录: {output_dir}")
    
    # 保存字符到标签的映射
    with open('character_mapping.json', 'w', encoding='utf-8') as f:
        json.dump(character_to_label, f, ensure_ascii=False, indent=2)
    
    return X_train_augmented, y_train_augmented, X_test, y_test, num_classes

# 其余的函数保持不变...

def create_model_1(input_shape, num_classes):
    """简单CNN模型"""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

def create_model_2(input_shape, num_classes):
    """更深的CNN模型"""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

def create_model_3(input_shape, num_classes):
    """ResNet风格模型"""
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    # 初始卷积层
    x = tf.keras.layers.Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)
    
    # 残差块
    def residual_block(x, filters, strides=1):
        shortcut = x
        
        # 主路径
        x = tf.keras.layers.Conv2D(filters, (3, 3), strides=strides, padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        
        # 快捷连接
        if strides != 1 or shortcut.shape[-1] != filters:
            shortcut = tf.keras.layers.Conv2D(filters, (1, 1), strides=strides)(shortcut)
            shortcut = tf.keras.layers.BatchNormalization()(shortcut)
        
        x = tf.keras.layers.Add()([x, shortcut])
        x = tf.keras.layers.ReLU()(x)
        return x
    
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = residual_block(x, 128, strides=2)
    x = residual_block(x, 128)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    
    x = residual_block(x, 256, strides=2)
    x = residual_block(x, 256)
    
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # 最终层
    x = tf.keras.layers.Dense(1024, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    return model

def create_model_4(input_shape, num_classes):
    """宽CNN模型"""
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        tf.keras.layers.Conv2D(512, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling2D(),
        
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.6),
        
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

def train_and_evaluate_models(X_train, y_train, X_test, y_test, num_classes):
    """训练并评估多个模型"""
    
    # 转换为分类格式
    y_train_categorical = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_categorical = tf.keras.utils.to_categorical(y_test, num_classes)
    
    models = {
        'Simple_CNN': create_model_1((64, 64, 1), num_classes),
        'Deep_CNN': create_model_2((64, 64, 1), num_classes),
        'ResNet_Style': create_model_3((64, 64, 1), num_classes),
        'Wide_CNN': create_model_4((64, 64, 1), num_classes)
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {model_name}...")
        print(f"Number of parameters: {model.count_params():,}")
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy')]
        )
        
        # 回调函数
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # 训练模型
        history = model.fit(
            X_train, y_train_categorical,
            batch_size=32,
            epochs=100,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # 在测试集上评估
        test_loss, test_accuracy, test_top5_accuracy = model.evaluate(
            X_test, y_test_categorical, verbose=0
        )
        
        results[model_name] = {
            'model': model,
            'history': history.history,
            'test_accuracy': test_accuracy,
            'test_top5_accuracy': test_top5_accuracy,
            'test_loss': test_loss
        }
        
        print(f"{model_name} Results:")
        print(f"  Test Accuracy: {test_accuracy:.4f}")
        print(f"  Test Top-5 Accuracy: {test_top5_accuracy:.4f}")
        print(f"  Test Loss: {test_loss:.4f}")
    
    return results

def find_best_model(results):
    """找到最佳模型"""
    best_model_name = None
    best_accuracy = 0
    
    for model_name, result in results.items():
        if result['test_accuracy'] > best_accuracy:
            best_accuracy = result['test_accuracy']
            best_model_name = model_name
    
    return best_model_name, results[best_model_name]

def plot_training_history(results):
    """绘制训练历史"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for idx, (model_name, result) in enumerate(results.items()):
        history = result['history']
        
        # 绘制训练和验证准确率
        axes[idx].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[idx].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[idx].set_title(f'{model_name}\nTest Acc: {result["test_accuracy"]:.4f}', fontsize=14, fontweight='bold')
        axes[idx].set_xlabel('Epoch', fontsize=12)
        axes[idx].set_ylabel('Accuracy', fontsize=12)
        axes[idx].legend(fontsize=10)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].tick_params(axis='both', which='major', labelsize=10)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_comparison(results):
    """绘制模型比较图"""
    model_names = list(results.keys())
    test_accuracies = [results[name]['test_accuracy'] for name in model_names]
    test_top5_accuracies = [results[name]['test_top5_accuracy'] for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 8))
    rects1 = ax.bar(x - width/2, test_accuracies, width, label='Top-1 Accuracy', alpha=0.8)
    rects2 = ax.bar(x + width/2, test_top5_accuracies, width, label='Top-5 Accuracy', alpha=0.8)
    
    ax.set_xlabel('Models', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                       xy=(rect.get_x() + rect.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontweight='bold')
    
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函数"""
    print("Starting Chinese Character Recognition AI System...")
    
    # 数据路径
    data_directory = r"C:\Users\user\handwritting_data_all\Data\Data\cleaned_data"
    
    # 加载和增强数据 - 限制处理的文件夹数量
    print("\nStep 1: Loading and augmenting character data...")
    X_train, y_train, X_test, y_test, num_classes = load_character_data(
        data_directory, 
        target_samples_per_class=200,
        max_folders=100  # 先处理前100个文件夹测试
    )
    
    if X_train is None:
        print("数据加载失败，程序退出!")
        return
    
    print(f"\n数据统计:")
    print(f"训练集形状: {X_train.shape}")
    print(f"训练标签形状: {y_train.shape}")
    print(f"测试集形状: {X_test.shape}")
    print(f"测试标签形状: {y_test.shape}")
    print(f"汉字类别数: {num_classes}")
    
    # 训练和评估模型
    print("\nStep 2: Training and evaluating models...")
    results = train_and_evaluate_models(X_train, y_train, X_test, y_test, num_classes)
    
    # 找到最佳模型
    print("\nStep 3: Finding the best model...")
    best_model_name, best_model_result = find_best_model(results)
    
    print(f"\n{'='*60}")
    print(f"最佳模型: {best_model_name}")
    print(f"最佳测试准确率: {best_model_result['test_accuracy']:.4f}")
    print(f"最佳Top-5准确率: {best_model_result['test_top5_accuracy']:.4f}")
    print(f"最佳测试损失: {best_model_result['test_loss']:.4f}")
    print(f"{'='*60}")
    
    # 绘制结果
    print("\nStep 4: Plotting results...")
    plot_training_history(results)
    plot_model_comparison(results)
    
    # 保存最佳模型
    print("\nStep 5: Saving the best model...")
    best_model = best_model_result['model']
    best_model.save('best_chinese_character_recognition_model.h5')
    
    print("最佳模型已保存为 'best_chinese_character_recognition_model.h5'")
    
    # 保存训练结果
    with open('training_results.json', 'w', encoding='utf-8') as f:
        json_results = {}
        for model_name, result in results.items():
            json_results[model_name] = {
                'test_accuracy': float(result['test_accuracy']),
                'test_top5_accuracy': float(result['test_top5_accuracy']),
                'test_loss': float(result['test_loss'])
            }
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    
    print("训练结果已保存为 'training_results.json'")
    
    return best_model

if __name__ == "__main__":
    # 运行主程序
    best_model = main()
    
    if best_model is not None:
        print("\n中文汉字识别AI系统完成!")
        print("您现在可以使用保存的模型进行预测。")