import streamlit as st
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from skimage.feature import hog
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(page_title="Vibe Coding ML Hub", layout="wide")


st.sidebar.title("AI/ML 交互演示系统")
task = st.sidebar.radio(
    "请选择实验项目:",
    ("1. HOG+BoW+SVM 图像分类", 
     "2. 神经网络反向传播演示", 
     "3. LeNet-5 CNN 训练与测试", 
     "4. ResNet 不同深度性能对比")
)

# ==========================================
# 任务 1: HOG + Bag of Words + SVM
# ==========================================
if task == "1. HOG+BoW+SVM 图像分类":
    st.header("1. 传统CV: HOG + Bag of Words + SVM")
    st.write("使用 digits 手写数据集进行特征提取与分类演示")
    
    if st.button("开始提取特征并训练 SVM"):
        with st.spinner("加载数据与提取 HOG 特征..."):
            
            # ===== 1. 加载数据 =====
            digits = load_digits()
            images = digits.images   # 原始图像
            labels = digits.target   # 标签
            
            # ===== 2. 提取 HOG 特征 =====
            hog_features = []
            for img in images:
                fd = hog(img,
                         orientations=8,
                         pixels_per_cell=(2, 2),
                         cells_per_block=(1, 1))
                hog_features.append(fd)
            hog_features = np.array(hog_features)
            
            # ===== 3. BoW =====
            st.write("正在构建视觉词典 (Bag of Words) - K-Means...")
            kmeans = KMeans(n_clusters=20, random_state=42, n_init='auto')
            bow_features = kmeans.fit_transform(hog_features)
            
            # ===== 4. 关键修复：同步split图像 =====
            X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
                bow_features,
                labels,
                images,
                test_size=0.3,
                random_state=42
            )
            
            # ===== 5. SVM训练 =====
            st.write("正在训练 SVM 分类器...")
            svm_clf = SVC(kernel='rbf')
            svm_clf.fit(X_train, y_train)
            
            acc = svm_clf.score(X_test, y_test)
            st.success(f"训练完成！模型在测试集上的准确率为: **{acc*100:.2f}%**")
            
            # ===== 6. 可视化 =====
            st.subheader("分类结果示例（Prediction vs Ground Truth）")

            fig, axes = plt.subplots(2, 5, figsize=(10, 4))

            for i, ax in enumerate(axes.flat):
                pred = svm_clf.predict([X_test[i]])[0]
                true = y_test[i]

                ax.imshow(img_test[i], cmap='gray')  # ✅ 已对齐
                
                # 颜色标注
                color = "green" if pred == true else "red"
                ax.set_title(f"P:{pred} / T:{true}", color=color)
                
                ax.axis('off')

            st.pyplot(fig)

# ==========================================
# 任务 2: 反向传播演示
# ==========================================
elif task == "2. 神经网络反向传播演示":
    st.header("2. 神经网络中反向传播的动态演示")
    
    st.markdown("$$ \\frac{\\partial L}{\\partial W} = \\frac{\\partial L}{\\partial \\hat{y}} \\cdot \\frac{\\partial \\hat{y}}{\\partial z} \\cdot \\frac{\\partial z}{\\partial W} $$")
    
    if st.button("开始训练演示"):
        X = np.array([[0,0], [0,1], [1,0], [1,1]])
        y = np.array([[0], [1], [1], [0]])
        
        np.random.seed(42)
        W1 = np.random.randn(2, 4)
        W2 = np.random.randn(4, 1)
        lr = 0.5
        
        def sigmoid(x): return 1 / (1 + np.exp(-x))
        def sigmoid_deriv(x): return x * (1 - x)
        
        loss_history = []
        chart_placeholder = st.empty()
        
        for epoch in range(1000):
            z1 = np.dot(X, W1)
            a1 = sigmoid(z1)
            z2 = np.dot(a1, W2)
            y_hat = sigmoid(z2)
            
            loss = np.mean(0.5 * (y - y_hat)**2)
            loss_history.append(loss)
            
            error2 = y - y_hat
            d_y_hat = error2 * sigmoid_deriv(y_hat)
            error1 = d_y_hat.dot(W2.T)
            d_a1 = error1 * sigmoid_deriv(a1)
            
            W2 += a1.T.dot(d_y_hat) * lr
            W1 += X.T.dot(d_a1) * lr
            
            if epoch % 10 == 0:
                fig, ax = plt.subplots(figsize=(6,3))
                ax.plot(loss_history)
                chart_placeholder.pyplot(fig)
                plt.close(fig)
        
        st.success("反向传播训练完成")

# ==========================================
# 任务 3: CNN
# ==========================================
elif task == "3. LeNet-5 CNN 训练与测试":
    st.header("3. LeNet-5 卷积神经网络")
    
    class LeNet5(nn.Module):
        def __init__(self):
            super(LeNet5, self).__init__()
            self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            x = x.view(-1, 16 * 5 * 5)
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.fc3(x)

    if st.button("启动 CNN 演示"):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        
        model = LeNet5()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        
        images, labels = next(iter(loader))
        
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        st.success(f"Loss: {loss.item():.4f}")

        st.image(torchvision.utils.make_grid(images[:8]).permute(1, 2, 0).numpy() * 0.5 + 0.5)

        st.subheader("CNN预测结果（Prediction vs Ground Truth）")

        _, preds = torch.max(outputs, 1)

        fig, axes = plt.subplots(2, 4, figsize=(8, 4))

        for i, ax in enumerate(axes.flat):
            img = images[i].squeeze().numpy()
            pred = preds[i].item()
            true = labels[i].item()

            ax.imshow(img, cmap='gray')
            ax.set_title(f"P:{pred} / T:{true}")
            ax.axis('off')

        st.pyplot(fig)

# ==========================================
# 任务 4: ResNet 深度对比
# ==========================================
elif task == "4. ResNet 不同深度性能对比":
    st.header("4. 预训练模型性能对比 (ResNet18 vs ResNet50)")
    
    uploaded_file = st.file_uploader("上传一张图片进行测试", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="待测试图片", use_column_width=True)
        
        if st.button("开始对比"):
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            img_t = transform(image).unsqueeze(0)
            
            # 加载模型
            with st.spinner("加载 ResNet18..."):
                model18 = resnet18(weights=ResNet18_Weights.DEFAULT)
                model18.eval()
            with st.spinner("加载 ResNet50..."):
                model50 = resnet50(weights=ResNet50_Weights.DEFAULT)
                model50.eval()
            
            col1, col2 = st.columns(2)
            
            # ResNet18 推理
            with col1:
                st.subheader("ResNet-18")
                start_t = time.time()
                with torch.no_grad():
                    out18 = model18(img_t)
                end_t = time.time()
                t18 = end_t - start_t
                st.write(f"推理耗时: **{t18:.4f} 秒**")
                
            # ResNet50 推理
            with col2:
                st.subheader("ResNet-50")
                start_t = time.time()
                with torch.no_grad():
                    out50 = model50(img_t)
                end_t = time.time()
                t50 = end_t - start_t
                st.write(f"推理耗时: **{t50:.4f} 秒**")
                
            st.info("结论：通常情况下，ResNet-50 由于网络层数更深、参数量更大，其特征提取能力更强（准确率上限更高），但随之而来的是推理耗时略长于 ResNet-18。")
 