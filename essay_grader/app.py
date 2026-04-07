import streamlit as st
import pandas as pd
import re

from src.nlp_features import extract_features
from src.similarity import compute_topic_similarity
from src.scoring import calculate_nlp_score
from src.llm_evaluator import evaluate_essay_llm


# --------------------------
# PAGE CONFIG & CSS
# --------------------------
st.set_page_config(page_title="AI Essay Grader", layout="centered")

st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 1rem;
    }
    .stApp {
        background-color: #0E1117;
        color: #E0E0E0;
    }
    
    /* Header styling */
    .title-text {
        color: #4CAF50;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .subtitle-text {
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Card styling for inputs */
    .input-container {
        background-color: #1E1E1E;
        padding: 2rem;
        border-radius: 15px;
        border: 1px solid #333;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }

    /* Button styling */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #4CAF50, #2E8B57);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #2E8B57, #4CAF50);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
        color: white;
    }
    
    /* Results cards */
    .metric-card {
        background-color: #1E1E1E;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #333;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------
# HEADER SECTION
# --------------------------
st.markdown("<h1 style='text-align:center;' class='title-text'>Automated Essay Grading System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;' class='subtitle-text'>NLP + LLM powered evaluation</p>", unsafe_allow_html=True)


# --------------------------
# INPUT SECTION (CARD STYLE)
# --------------------------
with st.container():
    st.markdown("### 📝 Essay Details")
    topic = st.text_input("Essay Topic", placeholder="Enter the topic of the essay here...")
    essay = st.text_area(
        "Paste Student Essay",
        placeholder="Copy and paste the essay content here...",
        height=350
    )


# --------------------------
# EVALUATION BUTTON
# --------------------------
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    evaluate_clicked = st.button("Evaluate Essay")


if evaluate_clicked:
    if not topic.strip() or not essay.strip():
        st.warning("⚠️ Please provide both a topic and an essay.")
    else:
        with st.spinner("🔍 Evaluating essay with NLP and LLM..."):
            # NLP FEATURES
            features = extract_features(essay)

            # TOPIC SIMILARITY
            topic_similarity = compute_topic_similarity(topic, essay)
            similarity_value = float(topic_similarity)

            # NLP SCORE
            nlp_score = calculate_nlp_score(features, topic_similarity)

            # LLM EVALUATION
            llm_result = evaluate_essay_llm(topic, essay)
            
            if llm_result.get("error") == "OLLAMA_CONNECTION_ERROR":
                st.error(f"❌ {llm_result.get('message')}")
                st.warning("⚠️ The evaluation continues using NLP features only, but LLM feedback and rubric scores will be unavailable.")
            
            llm_feedback_raw = llm_result.get("raw", "")
            
            # Extract results
            parsed_success = llm_result.get("success", False)
            relevance = llm_result.get("relevance")
            depth = llm_result.get("depth")
            structure = llm_result.get("structure")
            language = llm_result.get("language")
            critical = llm_result.get("critical")
            llm_feedback = llm_result.get("feedback", llm_feedback_raw)

        st.success("✅ Evaluation Complete!")
        st.divider()

        # --------------------------
        # RESULTS DASHBOARD
        # --------------------------
        st.markdown("## 📊 Results Dashboard")
        
        # OFF-TOPIC CHECK
        if similarity_value < 0.30:
            st.error("🚨 Essay is NOT related to the given topic.")
            st.metric("Final Score", "2 / 20", delta="-18 (Off-topic)", delta_color="inverse")
            st.info(
                "**System Feedback:** The essay content does not match the given topic. "
                "Although the writing may be clear, the subject matter deviates significantly "
                "from the prompt, resulting in a low score."
            )
        else:
            if parsed_success and all(v is not None for v in [relevance, depth, structure, language, critical]):
                total = relevance + depth + structure + language + critical
            else:
                st.warning("⚠️ Could not parse LLM output perfectly. Using NLP fallback for score.")
                total = int(round(nlp_score))

            # TOP COLUMNS: Summary Metrics
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.metric("Final Score", f"{total} / 20")
            with res_col2:
                st.metric("Topic Match", f"{similarity_value*100:.1f}%")
            with res_col3:
                st.metric("NLP Score", f"{nlp_score} / 20")

            st.divider()

            # MIDDLE COLUMNS: Rubric & Charts
            dash_col1, dash_col2 = st.columns([1, 1], gap="large")

            with dash_col1:
                st.markdown("### 📋 Rubric Breakdown")
                st.metric("Relevance to Topic", f"{relevance if relevance is not None else 'N/A'}/4")
                st.metric("Depth of Analysis", f"{depth if depth is not None else 'N/A'}/5")
                st.metric("Structure & Organization", f"{structure if structure is not None else 'N/A'}/4")
                st.metric("Language & Clarity", f"{language if language is not None else 'N/A'}/4")
                st.metric("Critical Thinking", f"{critical if critical is not None else 'N/A'}/3")

            with dash_col2:
                st.markdown("### 📈 Visual Analysis")
                rubric_labels = ["Relevance", "Depth", "Structure", "Language", "Critical"]
                rubric_scores = [
                    relevance if relevance is not None else 0,
                    depth if depth is not None else 0,
                    structure if structure is not None else 0,
                    language if language is not None else 0,
                    critical if critical is not None else 0,
                ]
                df = pd.DataFrame({"Rubric": rubric_labels, "Score": rubric_scores})
                st.bar_chart(df.set_index("Rubric"), color="#4CAF50")

            st.divider()

            # FEEDBACK SECTION
            st.markdown("### 💡 LLM Feedback")
            st.info(llm_feedback)

            # RAW OUTPUT (Collapsible)
            with st.expander("🛠️ View Raw LLM Output (JSON)"):
                st.code(llm_feedback_raw, language="json")

        st.markdown("---")
        st.caption("Powered by Llama3 (Ollama) & Advanced NLP")