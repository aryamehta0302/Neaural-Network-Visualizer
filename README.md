# 🧠 Neural Network Visualizer

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![MNIST](https://img.shields.io/badge/Dataset-MNIST-blue?style=for-the-badge)](http://yann.lecun.com/exdb/mnist/)
[![Accuracy](https://img.shields.io/badge/Accuracy-99.24%25-brightgreen?style=for-the-badge)]()

**An interactive web app that lets you draw digits and watch a neural network recognize them in real-time!**

Built with ❤️ by **Arya Mehta**

---

## 🎯 What is this?

Ever wondered how AI actually "sees" and recognizes handwritten numbers? This project makes it super easy to understand!

You simply **draw a digit (0-9)** on a canvas, and the AI:
1. Shows you what it "sees" (a tiny 28×28 pixel image)
2. Displays the neural network lighting up as it thinks
3. Tells you which digit it recognized with confidence percentages

It's like looking inside the brain of an AI! 🤯

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎨 **Draw & Predict** | Draw any digit and get instant AI predictions |
| 👁️ **See What AI Sees** | Watch your drawing get converted to 28×28 pixels |
| 🔮 **Live Visualization** | See neurons light up as the network processes your drawing |
| 📊 **Confidence Scores** | View probability percentages for all 10 digits |
| 📱 **Mobile Friendly** | Works on phones and tablets too! |
| ⚡ **99.24% Accurate** | State-of-the-art CNN model trained on MNIST |

---

## 🚀 Quick Start

### Step 1: Clone the project

```bash
git clone https://github.com/yourusername/neural-network-visualizer.git
cd neural-network-visualizer
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train the AI (one-time setup)

```bash
python train_model.py
```

This takes about 5-10 minutes. You'll see the AI learning and improving its accuracy!

### Step 4: Run the app

```bash
python app.py
```

### Step 5: Open in browser

Go to **http://localhost:5000** and start drawing! ✏️

---

## 🧩 How Does It Work?

### The Simple Version

1. **You draw** → Your drawing gets shrunk to a tiny 28×28 pixel image
2. **AI processes** → The neural network looks at those pixels
3. **Pattern matching** → It finds patterns like curves, lines, and shapes
4. **Decision** → It picks the digit that matches best

### The Technical Version

This project uses a **Convolutional Neural Network (CNN)** - the same type of AI used in face recognition, self-driving cars, and medical imaging!

```
Your Drawing (280×280 pixels)
        ↓
   Preprocessing (centering, resizing to 28×28)
        ↓
   Conv Layer 1 (32 filters - finds edges and curves)
        ↓
   Conv Layer 2 (64 filters - finds shapes and patterns)
        ↓
   Fully Connected (128 neurons - combines everything)
        ↓
   Output (10 neurons - one for each digit 0-9)
        ↓
   🎉 Prediction!
```

---

## 📁 Project Structure

```
neural-network-visualizer/
│
├── 🎨 Frontend
│   ├── index.html          # Main webpage
│   └── static/
│       ├── styles.css      # Beautiful dark theme styling
│       └── script.js       # Drawing canvas & visualizations
│
├── 🧠 Backend
│   ├── app.py              # Flask web server
│   ├── model.py            # CNN architecture definition
│   ├── preprocessing.py    # Image processing (centering, normalization)
│   └── train_model.py      # Training script
│
├── 📦 Data & Models
│   ├── data/               # MNIST dataset (auto-downloaded)
│   └── models/
│       └── mnist_cnn.pth   # Trained model weights
│
└── 📄 Documentation
    ├── README.md           # You are here!
    └── requirements.txt    # Python dependencies
```

---

## 🔧 Requirements

- **Python 3.8 or higher**
- Modern web browser (Chrome, Firefox, Safari, Edge)
- About 500MB disk space (for dataset and model)

### Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | Deep learning framework |
| `torchvision` | MNIST dataset & image transforms |
| `flask` | Web server |
| `flask-cors` | Cross-origin requests |
| `numpy` | Numerical operations |
| `scipy` | Image processing (center of mass) |
| `Pillow` | Image manipulation |

---

## 🎓 What You'll Learn

This project is perfect for understanding:

- ✅ How neural networks "see" images
- ✅ What preprocessing means and why it matters
- ✅ How convolutional layers detect features
- ✅ Why centering images improves accuracy
- ✅ How probability distributions work in classification
- ✅ The difference between training and inference

---

## 🛠️ Customization

### Change the brush size
In `static/script.js`, modify:
```javascript
brushSize: 20,  // Change this number
```

### Retrain with more epochs
In `train_model.py`, modify:
```python
num_epochs = 15  # Increase for potentially better accuracy
```

### Adjust the UI colors
In `static/styles.css`, modify the CSS variables:
```css
--accent-primary: #6366f1;   /* Main purple color */
--accent-secondary: #a855f7; /* Secondary purple */
```

---

## 🐛 Troubleshooting

### "Model not found" error
Run the training script first:
```bash
python train_model.py
```

### Predictions seem wrong
- Draw digits **clearly and large** in the center
- Use a **thicker stroke** (the brush is already set to 20px)
- Try **drawing like you normally write** - the AI was trained on handwritten digits

### Page not loading
Make sure the Flask server is running:
```bash
python app.py
```
Then open http://localhost:5000

---

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| Architecture | CNN (2 conv + 2 FC layers) |
| Training Data | 60,000 MNIST images |
| Test Accuracy | **99.24%** |
| Training Time | ~5 minutes on CPU |
| Inference Time | <50ms per prediction |

---

## 🙏 Acknowledgments

- **MNIST Dataset** - Yann LeCun and team for the classic handwritten digit dataset
- **PyTorch** - For making deep learning accessible
- **Flask** - For the simple and elegant web framework

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👨‍💻 Author

**Arya Mehta**

Built as an educational project to help everyone understand how neural networks work!

If you found this helpful, give it a ⭐ on GitHub!

---

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-Python-1f425f.svg?style=flat-square" alt="Made with Python">
  <img src="https://img.shields.io/badge/Made%20with-❤️-red.svg?style=flat-square" alt="Made with Love">
</p>
