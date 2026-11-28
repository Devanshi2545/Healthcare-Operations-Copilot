# 🏥 Healthcare Operations Copilot
### Smarter Hospital Operations. Better Clinical Insights.

**Built for TuteDude Buildathon 2026**

**Team Anubhav and Jas**  
Team Members: Jaskaran | Anubhav | Devanshi

---

## 💡 About the Project

Hospitals deal with a huge amount of information every single day. From patient records and billing data to medical reports and X-rays, managing everything efficiently can be challenging.

We wanted to build something that could make some of these everyday tasks easier.

That's how we came up with **Healthcare Operations Copilot** — an AI-powered platform that combines hospital data assistance with AI-based chest X-ray classification.

Our goal is simple: make hospital information easier to access and bring useful AI capabilities into one place.

## 🚀 What Does It Do?

Our platform brings together two main features:

### 1. 🤖 AI Operations Copilot

Imagine being able to ask questions about hospital data just like you would ask a person, without having to write SQL queries yourself.

That's what our AI Ops Copilot aims to do.

- Allows users to ask questions in natural language.
- Uses LangChain and Google Gemini to interpret questions and generate SQL queries.
- Retrieves relevant information from the SQLite database.
- Displays results through an interactive chat interface.
- Includes a heuristic fallback mechanism to handle supported queries when the AI-based approach is unavailable.

**Example:**

Instead of manually writing SQL, a user can simply ask:

> Show me the monthly patient admissions by department.

The copilot processes the request and retrieves the relevant information from the database.

### 2. 🫁 AI-Powered X-Ray Classifier

The second part of our project focuses on chest X-ray image analysis.

We integrated a deep-learning model based on **DenseNet121** to classify uploaded chest X-ray images into two categories:

- NORMAL
- PNEUMONIA

But we didn't want the system to simply return a prediction. We also wanted users to understand which parts of the image influenced the model's output.

That's why we integrated **Grad-CAM (Gradient-weighted Class Activation Mapping)**.

It generates a heatmap highlighting image regions that contributed to the model's prediction.

The interface displays:
- Uploaded X-ray image.
- Predicted classification.
- Confidence score.
- Class probabilities.
- Grad-CAM visualization.

## 🏗️ How We Built It

The application brings together different technologies, each handling a specific responsibility.

**High-level architecture:**

```text
              USER
                |
                v
          STREAMLIT UI
                |
                v
           FASTAPI
                |
       +--------+--------+
       |                 |
       v                 v
   AI OPS COPILOT    X-RAY CLASSIFIER
       |                 |
       v                 v
 LANGCHAIN + GEMINI   DENSENET121
       |                 |
       v                 v
 SQLITE DATABASE      GRAD-CAM
       |                 |
       +--------+--------+
                |
                v
         RESULTS TO USER
```

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | Interactive user interface |
| FastAPI | Backend API |
| SQLite | Database management |
| LangChain | AI agent integration |
| Google Gemini | Natural language processing and query generation |
| PyTorch | Deep learning |
| DenseNet121 | X-ray image classification |
| Grad-CAM | Model explainability |

## 🌟 Why This Project?

We believe AI should not just be about making predictions. It should help people access information, understand results, and make workflows more efficient.

Through this project, we explored how generative AI, database querying, and computer vision can work together in a healthcare-focused application.

This project is also a learning experience for us — from integrating AI models to connecting backend services and building an interactive application.

## 🔮 What's Next?

We would love to take this project further.

Some of the improvements we have in mind include:

- **Mobile Application:** Making the platform accessible on mobile devices.
- **More Disease Classifications:** Expanding beyond pneumonia classification.
- **EHR Integration:** Connecting with electronic health record systems.
- **Real-Time Alerts:** Introducing alerts for important operational updates.
- **Improved AI Capabilities:** Making the copilot more accurate, reliable, and useful.

## ⚠️ Important Note

Healthcare Operations Copilot is a prototype developed for educational and demonstration purposes.

The X-ray classifier is not a replacement for professional medical evaluation or diagnosis. Its predictions should not be used independently for clinical decisions.

## 👥 Meet the Team

**Team Anubhav and Jas**

- Jaskaran
- Anubhav
- Devanshi

Built with curiosity, teamwork, and a shared interest in using AI to solve real-world problems.

---

### ❤️ A Final Note

This project started with an idea: what if hospital operations could become a little smarter with the help of AI?

We brought together different technologies, experimented with AI integration, worked through implementation challenges, and turned that idea into a working prototype.

There is still a lot we want to improve, but we're excited about what we've built and where it can go next.

**Built for TuteDude Buildathon 2026.**

*Making healthcare workflows smarter, one step at a time.* 