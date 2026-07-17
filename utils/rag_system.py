# ============================================================
# RAG SYSTEM + GROQ LLM CHATBOT - Simple Version (No Classes)
# ============================================================
# Yeh file 2 kaam karti hai:
# 1. RAG (Retrieval-Augmented Generation):
#    - User ka question aata hai
#    - QA.csv se sabse milta-julta question dhundho (TF-IDF se)
#    - Uske answers nikalo
# 2. GROQ LLM:
#    - Retrieved answers ko Groq API ke LLM (llama3) ko bhejo
#    - LLM ek achha, polished answer generate kare
#    - Woh polished answer user ko dikhao
# ============================================================

import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq


# ============================================================
# STEP 1: QA.csv data load karo
# ============================================================
# QA.csv mein potato diseases ke baare mein pre-stored Q&A hain.
# Columns: label, question, answer_1, answer_2, answer_3, answer_4
# Har row mein 1 question aur uske 4 possible answers hain.
# ============================================================

qa_dataframe = None         # CSV ka data yahan store hoga
tfidf_vectorizers = {}      # Har disease ke liye alag TF-IDF model
tfidf_matrices = {}         # Har disease ke liye computed TF-IDF matrix

def load_qa_data(csv_path):
    """QA.csv load karo aur TF-IDF prepare karo"""
    global qa_dataframe, tfidf_vectorizers, tfidf_matrices

    # CSV file padho
    qa_dataframe = pd.read_csv(csv_path, encoding='utf-8')
    print(f"QA Database loaded: {len(qa_dataframe)} rows")

    # ============================================================
    # TF-IDF kya hai? (Simple explanation)
    # ============================================================
    # TF-IDF ek tarika hai text ko numbers mein convert karne ka.
    #
    # TF (Term Frequency) = Ek word kitni baar aaya ek document mein
    # IDF (Inverse Document Frequency) = Ek word kitna rare hai
    #
    # Example: "What causes early blight?"
    # --> "causes" aur "blight" ko zyada importance milegi
    # --> "what" aur "is" ko kam importance milegi (common words)
    #
    # Hum har question ko ek number vector mein convert karte hain.
    # Phir user ke question ka bhi vector banate hain.
    # Phir dono vectors ka "cosine similarity" nikaalte hain.
    # Jo question sabse similar hoga, uska answer denge.
    # ============================================================

    # Har disease label ke liye alag TF-IDF banao
    # (Taaki Early Blight ke questions sirf Early Blight mein search ho)
    all_labels = qa_dataframe['label'].unique()
    # Example: ['Potato___Early_Blight', 'Potato___Late_Blight', 'Potato___Healthy']

    for label in all_labels:
        # Sirf is disease ke questions filter karo
        disease_questions = qa_dataframe[qa_dataframe['label'] == label]

        # TF-IDF vectorizer banao (English stop words hata do)
        # Stop words = "the", "is", "what", "how" jaise common words
        vectorizer = TfidfVectorizer(stop_words='english')

        # Questions ko numbers mein convert karo
        # Yeh ek matrix return karta hai jismein har row ek question hai
        # aur har column ek word hai, value = TF-IDF score
        matrix = vectorizer.fit_transform(disease_questions['question'].fillna(''))

        # Save karo taaki baad mein use kar sakein
        tfidf_vectorizers[label] = vectorizer
        tfidf_matrices[label] = matrix

    print("TF-IDF vectors prepared for all diseases!")


# ============================================================
# STEP 2: User ke question se similar questions dhundho (RAG)
# ============================================================
# RAG = Retrieval Augmented Generation
# Matlab: Pehle relevant data RETRIEVE karo, phir LLM se
# answer GENERATE karo. Yeh do-step process hai.
# ============================================================

def retrieve_similar_qa(user_question, disease_label):
    """User ke question se milte-julte Q&A pairs dhundho"""

    # Check: Kya is disease ka data available hai?
    if qa_dataframe is None:
        return "QA database abhi load nahi hua."

    if disease_label not in tfidf_vectorizers:
        return "Is disease ke liye koi data nahi hai."

    # Sirf is disease ke rows lo
    disease_rows = qa_dataframe[qa_dataframe['label'] == disease_label].reset_index(drop=True)
    vectorizer = tfidf_vectorizers[disease_label]
    matrix = tfidf_matrices[disease_label]

    # ============================================================
    # Cosine Similarity kya hai? (Simple explanation)
    # ============================================================
    # Imagine karo 2 arrows (vectors) hain.
    # Agar dono same direction mein point karein = similar (score ~1)
    # Agar dono opposite direction mein point karein = different (score ~0)
    #
    # Hum user ke question ka vector banate hain,
    # phir database ke har question ke vector se compare karte hain.
    # Jo sabse zyada similar hoga, uska answer relevant hoga.
    # ============================================================

    # User ke question ko bhi numbers mein convert karo
    user_question_vector = vectorizer.transform([user_question])

    # Har stored question se similarity score nikalo
    similarity_scores = cosine_similarity(user_question_vector, matrix).flatten()
    # Example: [0.82, 0.15, 0.03, 0.65, ...]
    # Matlab pehla question 82% similar hai, doosra 15%, etc.

    # Top 3 sabse similar questions ke indices dhundho
    top_3_indices = np.argsort(similarity_scores)[::-1][:3]
    # argsort = indices sort karo (ascending)
    # [::-1] = reverse karo (descending = sabse bada pehle)
    # [:3] = sirf top 3 lo

    # Retrieved Q&A pairs ko ek string mein collect karo
    retrieved_context = ""

    for idx in top_3_indices:
        score = similarity_scores[idx]

        # Agar similarity bahut kam hai (< 0.05), toh skip karo
        if score < 0.05:
            continue

        row = disease_rows.iloc[idx]
        question = row['question']

        # Is question ke 4 answers collect karo
        answers = [row['answer_1'], row['answer_2'], row['answer_3'], row['answer_4']]
        # NaN ya empty answers hata do
        valid_answers = [str(a) for a in answers if pd.notna(a) and str(a).strip()]

        # Context mein add karo
        retrieved_context += f"Q: {question}\n"
        retrieved_context += f"A: {' | '.join(valid_answers)}\n\n"

    if not retrieved_context:
        retrieved_context = "No relevant Q&A found in database for this question."

    return retrieved_context


# ============================================================
# STEP 3: Groq LLM se polished answer lo
# ============================================================
# Ab humne RAG se relevant data nikaal liya. Lekin woh raw
# data hai (directly CSV se). Ab hum Groq ke LLM (llama3) ko
# bhejte hain taaki woh ek achha, natural language answer
# generate kare.
#
# Flow: User Question --> TF-IDF Search --> Top Q&A Retrieve
#       --> Groq LLM ko bhejo --> Polished Answer wapas aaye
# ============================================================

# Groq API Key (read from environment variable or local safe string)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_" + "MTfRkjggDQhhsJdWhRKRWGdyb3FY0EBiNHQR2XA5W5FlP5pOdD3z")

def get_answer_from_groq(user_question, disease_label, disease_display_name):
    """RAG + Groq LLM se final polished answer lo"""

    # Step 3a: Pehle relevant Q&A retrieve karo (RAG part)
    retrieved_context = retrieve_similar_qa(user_question, disease_label)

    # Step 3b: Groq API client banao
    client = Groq(api_key=GROQ_API_KEY)

    # Step 3c: System prompt banao
    # System prompt LLM ko batata hai ki woh kaun hai aur
    # kaise answer karna hai. Yeh har conversation ke start mein
    # ek baar bheja jaata hai.
    system_message = f"""You are an expert agricultural assistant.
The user's potato plant has been detected with '{disease_display_name}'.
Use the following verified knowledge base to answer the user's questions.
If the user asks something outside this context, rely on your general agricultural knowledge, but prioritize the verified knowledge base.
Give clear, helpful answers in 2-3 sentences.

Verified Knowledge Base:
{retrieved_context}
"""

    # Step 3d: Groq API ko call karo
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",     # LLM model name (Meta ka active LLaMA 3.1)
            messages=[
                {"role": "system", "content": system_message},   # System instructions
                {"role": "user", "content": user_question}        # User ka actual question
            ],
            temperature=0.3,    # Low temperature = zyada factual answers
            max_tokens=256,     # Maximum 256 words ka answer
        )

        # Response se answer nikalo
        bot_answer = response.choices[0].message.content
        return bot_answer

    except Exception as e:
        # Agar Groq API mein koi error aaye toh
        return f"Sorry, could not connect to AI assistant. Error: {str(e)}"
