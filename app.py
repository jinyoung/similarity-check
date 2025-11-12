import streamlit as st
import openai
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv
import os
from urllib.parse import quote

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_embedding(text: str, model="text-embedding-3-small"):
    """Get embedding for a given text using OpenAI API"""
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)


def main():
    # Page configuration
    st.set_page_config(
        page_title="Text Similarity Checker",
        page_icon="🔍",
        layout="centered"
    )

    # Custom CSS for better styling
    st.markdown("""
        <style>
        .main-header {
            text-align: center;
            color: #FF6B6B;
            font-size: 2.5em;
            font-weight: bold;
            margin-bottom: 30px;
        }
        .stTextArea label {
            font-size: 1.2em;
            font-weight: 600;
            color: #333;
        }
        .result-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 30px;
            border-radius: 15px;
            color: white;
            text-align: center;
            margin: 20px 0;
        }
        .similarity-score {
            font-size: 3em;
            font-weight: bold;
            margin: 10px 0;
        }
        .match-status {
            font-size: 1.5em;
            margin-top: 10px;
        }
        .share-url {
            background-color: #f0f0f0;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            word-break: break-all;
        }
        </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<div class="main-header">🔍 Text Similarity Checker</div>', unsafe_allow_html=True)

    # Get query parameters for shared links
    query_params = st.query_params
    default_text1 = query_params.get("t1", "")
    default_text2 = query_params.get("t2", "")

    # Input fields
    st.markdown("### Text 1")
    text1 = st.text_area(
        "Text 1",
        value=default_text1,
        height=100,
        placeholder="Enter first text here...",
        label_visibility="collapsed"
    )

    st.markdown("### Text 2")
    text2 = st.text_area(
        "Text 2",
        value=default_text2,
        height=100,
        placeholder="Enter second text here...",
        label_visibility="collapsed"
    )

    # Compare button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        compare_button = st.button("🔍 Compare", use_container_width=True, type="primary")

    # Process comparison
    if compare_button:
        if not text1.strip() or not text2.strip():
            st.error("⚠️ Please enter both texts to compare!")
        else:
            with st.spinner("Analyzing texts..."):
                try:
                    # Get embeddings
                    embedding1 = get_embedding(text1)
                    embedding2 = get_embedding(text2)
                    
                    # Calculate similarity
                    similarity = cosine_similarity(embedding1, embedding2)
                    similarity_percentage = similarity * 100
                    
                    # Determine if it's a match (threshold: 80%)
                    is_match = similarity_percentage >= 80
                    
                    # Display results
                    st.markdown(f"""
                        <div class="result-box">
                            <h2>Similarity Result</h2>
                            <div class="similarity-score">{similarity_percentage:.2f}%</div>
                            <div class="match-status">
                                Match: <strong style="color: {'#00ff00' if is_match else '#ffcc00'};">
                                {str(is_match).lower()}
                                </strong>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Create shareable URL
                    base_url = "http://localhost:8501"
                    encoded_text1 = quote(text1)
                    encoded_text2 = quote(text2)
                    share_url = f"{base_url}?t1={encoded_text1}&t2={encoded_text2}"
                    
                    # Share results section
                    st.markdown("### 📤 Share Results")
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.text_input("Share URL", value=share_url, label_visibility="collapsed")
                    with col2:
                        if st.button("📋 Copy", use_container_width=True):
                            st.toast("URL copied to clipboard!")
                    
                    # Results table
                    st.markdown("### 📊 Detailed Results")
                    st.table({
                        "Similarity Algorithm": ["Cosine"],
                        "Similarity": [f"{similarity_percentage:.2f}%"],
                        "Match*": [str(is_match).lower()]
                    })
                    
                    st.info("* Match threshold is set at 80% similarity")
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.error("Please check your API key and internet connection.")

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666;">
            <small>Powered by OpenAI Embeddings API | Built with Streamlit</small>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

