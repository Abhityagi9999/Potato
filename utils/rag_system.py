# ============================================================
# RAG SYSTEM with FAISS VECTOR DATABASE + GROQ LLM
# ============================================================
# Short Summary:
# 1. QA.csv ke questions ko float32 vectors banakar FAISS vector DB mein store karte hain.
# 2. User ke question ka vector banakar FAISS DB mein match (search) karte hain.
# 3. Best matches se 2 random answers retrieve karte hain.
# 4. Groq LLM (llama-3.1-8b-instant) un 2 answers ko shi way mein form karke deta hai.
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from groq import Groq

# Groq API Key
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_" + "MTfRkjggDQhhsJdWhRKRWGdyb3FY0EBiNHQR2XA5W5FlP5pOdD3z")

# Data storage variables
qa_dataframe = None
vectorizers = {}       # Har disease ke liye TF-IDF vectorizer
faiss_indexes = {}     # Har disease ke liye FAISS vector database index


# Text normalization function taaki 'prevented'/'preventing' automatically 'prevent' se match ho jaye
def normalize_text(text):
    if not isinstance(text, str):
        return ""
    words = text.lower().replace('?', ' ').replace('.', ' ').replace(',', ' ').split()
    normalized = []
    for w in words:
        if w.endswith('ing') and len(w) > 5: w = w[:-3]
        elif w.endswith('ed') and len(w) > 4: w = w[:-2]
        elif w.endswith('es') and len(w) > 4: w = w[:-2]
        elif w.endswith('s') and len(w) > 3: w = w[:-1]
        normalized.append(w)
    return ' '.join(normalized)


# ============================================================
# STEP 1: QA.csv load karke FAISS Vector Database banao
# ============================================================
def load_qa_data(csv_path):
    global qa_dataframe, vectorizers, faiss_indexes

    qa_dataframe = pd.read_csv(csv_path, encoding='utf-8')
    all_labels = qa_dataframe['label'].unique()

    for label in all_labels:
        # 1. Is disease ke rows filter karo
        disease_rows = qa_dataframe[qa_dataframe['label'] == label]
        
        # 2. Question + sabhi Answers ko combine karke normalize karo (Taaki har keyword accurately index ho)
        combined_texts = []
        for _, row in disease_rows.iterrows():
            full_text = str(row['question']) + ' ' + str(row['answer_1']) + ' ' + str(row['answer_2']) + ' ' + str(row['answer_3']) + ' ' + str(row['answer_4'])
            combined_texts.append(normalize_text(full_text))

        # 3. TF-IDF Vectorizer se numbers (vectors) me convert karo
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(combined_texts).toarray()

        # 4. FAISS ko float32 format me vectors chahiye hote hain
        vectors_float32 = np.ascontiguousarray(tfidf_matrix, dtype=np.float32)
        
        # Cosine similarity ke liye vectors ko normalize karo
        faiss.normalize_L2(vectors_float32)
        dimension = vectors_float32.shape[1]

        # 5. FAISS Vector Database Index (Inner Product / Cosine Similarity) banao
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors_float32)

        vectorizers[label] = vectorizer
        faiss_indexes[label] = index

    print("✅ FAISS Vector Database successfully created for all diseases!")


# ============================================================
# STEP 2: FAISS DB se 2 Random Answers Retrieve Karo
# ============================================================
def retrieve_similar_qa(user_question, disease_label):
    if qa_dataframe is None or disease_label not in faiss_indexes:
        return []

    # 1. User ke question ko normalize karke float32 vector banao
    vectorizer = vectorizers[disease_label]
    faiss_index = faiss_indexes[disease_label]
    
    clean_query = normalize_text(user_question)
    query_vector = vectorizer.transform([clean_query]).toarray()
    query_float32 = np.ascontiguousarray(query_vector, dtype=np.float32)
    faiss.normalize_L2(query_float32)

    # 2. FAISS Vector Database me match (search) karo (Top 1 best matching question)
    scores, matched_indices = faiss_index.search(query_float32, k=1)

    # 3. Sirf Top 1 best matched question ke 4 answers nikaalo
    disease_rows = qa_dataframe[qa_dataframe['label'] == disease_label].reset_index(drop=True)
    collected_answers = []

    best_idx = matched_indices[0][0]
    if best_idx >= 0 and best_idx < len(disease_rows):
        row = disease_rows.iloc[best_idx]
        for col in ['answer_1', 'answer_2', 'answer_3', 'answer_4']:
            ans = str(row[col])
            if pd.notna(row[col]) and ans.strip() != '' and ans != 'nan':
                collected_answers.append(ans.strip())

    # 4. Usi exact question ke 4 answers me se koi 2 Random Answers retrieve karo
    if len(collected_answers) >= 2:
        return random.sample(collected_answers, 2)
    elif len(collected_answers) == 1:
        return collected_answers
    else:
        return ["Consult an agricultural expert or inspect the leaves for proper fungicide treatment."]


# ============================================================
# STEP 3: Groq LLM se polished answer lo
# ============================================================
def get_answer_from_groq(user_question, disease_label, disease_display_name):
    # 1. FAISS vector database se 2 random answers retrieve karo
    retrieved_answers = retrieve_similar_qa(user_question, disease_label)
    answers_context = "\n- ".join(retrieved_answers)

    # 2. Groq API client initialize karo
    client = Groq(api_key=GROQ_API_KEY)

    # 3. System instructions (Retrieved answers ko exactly form karne ke liye, bina hallucination ke)
    system_message = f"""You are an expert agricultural assistant for potato plants diagnosed with '{disease_display_name}'.
Below are 2 factual answers retrieved from our FAISS vector database specifically matching the user's question.
You MUST strictly rephrase these exact 2 points into 2 natural, clear sentences.
CRITICAL: Do NOT add any outside knowledge, extra tips, or facts that are NOT explicitly written in the points below!

Retrieved Answers from FAISS Vector DB:
- {answers_context}
"""

    # 4. Groq LLM ko call karo (max_tokens=90 taaki answer chhota aur exact ho)
    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_question}
            ],
            temperature=0.2,
            max_tokens=90
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error communicating with AI server: {str(e)}"
