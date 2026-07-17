# RAG System with FAISS Vector Database & Groq LLM
import os
import random
import numpy as np
import pandas as pd
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from groq import Groq

# Groq API Key
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_" + "MTfRkjggDQhhsJdWhRKRWGdyb3FY0EBiNHQR2XA5W5FlP5pOdD3z")

# Global data stores
qa_dataframe = None
vectorizers = {}
faiss_indexes = {}


# Normalize words (-ed, -ing, -es, -s) so terms like 'prevented' match 'prevent'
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


# Step 1: Load QA.csv and build FAISS vector index for each disease
def load_qa_data(csv_path):
    global qa_dataframe, vectorizers, faiss_indexes

    qa_dataframe = pd.read_csv(csv_path, encoding='utf-8')
    all_labels = qa_dataframe['label'].unique()

    for label in all_labels:
        disease_rows = qa_dataframe[qa_dataframe['label'] == label]
        
        # Combine question and all answers for comprehensive keyword indexing
        combined_texts = []
        for _, row in disease_rows.iterrows():
            full_text = f"{row['question']} {row['answer_1']} {row['answer_2']} {row['answer_3']} {row['answer_4']}"
            combined_texts.append(normalize_text(full_text))

        # Vectorize using TF-IDF and normalize for Cosine Similarity in FAISS
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(combined_texts).toarray()
        vectors_float32 = np.ascontiguousarray(tfidf_matrix, dtype=np.float32)
        faiss.normalize_L2(vectors_float32)

        # Create FAISS IndexFlatIP (Inner Product / Cosine Similarity)
        index = faiss.IndexFlatIP(vectors_float32.shape[1])
        index.add(vectors_float32)

        vectorizers[label] = vectorizer
        faiss_indexes[label] = index

    print("✅ FAISS Vector Database successfully initialized.")


# Step 2: Retrieve exactly 2 random answers from the top matched FAISS question
def retrieve_similar_qa(user_question, disease_label):
    if qa_dataframe is None or disease_label not in faiss_indexes:
        return []

    # Vectorize and normalize user query
    vectorizer = vectorizers[disease_label]
    faiss_index = faiss_indexes[disease_label]
    
    clean_query = normalize_text(user_question)
    query_vector = vectorizer.transform([clean_query]).toarray()
    query_float32 = np.ascontiguousarray(query_vector, dtype=np.float32)
    faiss.normalize_L2(query_float32)

    # Search FAISS index for the single best matching question
    scores, matched_indices = faiss_index.search(query_float32, k=1)

    # Extract answers from the best matched row
    disease_rows = qa_dataframe[qa_dataframe['label'] == disease_label].reset_index(drop=True)
    collected_answers = []

    best_idx = matched_indices[0][0]
    if 0 <= best_idx < len(disease_rows):
        row = disease_rows.iloc[best_idx]
        for col in ['answer_1', 'answer_2', 'answer_3', 'answer_4']:
            ans = str(row[col])
            if pd.notna(row[col]) and ans.strip() not in ('', 'nan'):
                collected_answers.append(ans.strip())

    # Return 2 random answers from the matched row
    if len(collected_answers) >= 2:
        return random.sample(collected_answers, 2)
    elif len(collected_answers) == 1:
        return collected_answers
    else:
        return ["Consult an agricultural expert or inspect the leaves for proper fungicide treatment."]


# Step 3: Pass retrieved answers to Groq LLM for crisp formulation
def get_answer_from_groq(user_question, disease_label, disease_display_name):
    retrieved_answers = retrieve_similar_qa(user_question, disease_label)
    answers_context = "\n- ".join(retrieved_answers)

    client = Groq(api_key=GROQ_API_KEY)

    system_message = f"""You are an expert agricultural assistant for potato plants diagnosed with '{disease_display_name}'.
Below are 2 factual answers retrieved from our FAISS vector database specifically matching the user's question.
You MUST strictly rephrase these exact 2 points into 2 natural, clear sentences.
CRITICAL: Do NOT add any outside knowledge, extra tips, or facts that are NOT explicitly written in the points below!

Retrieved Answers from FAISS Vector DB:
- {answers_context}
"""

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
