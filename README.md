# Self-reflection-with-RAG-
Ismein AI sirf jawab nahi deta, balki jawab dene ke baad khud ko cross-check karta hai ki usne jo likha hai wo sach hai ya nahi. Agar use galti milti hai, toh wo use sudhar kar final answer deta hai.

# Libraries: pip install langchain openai chromadb

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. AI Model Setup (Yahan hum logic set kar rahe hain)
llm = ChatOpenAI(model="gpt-4o", temperature=0) # Temperature 0 matlab AI "creative" nahi "factual" rahega

# 2. Step 1: Draft Answer (AI pehle ek kachha jawab likhega)
draft_prompt = ChatPromptTemplate.from_template("""
Tum ek expert researcher ho. Niche diye gaye CONTEXT ka istemal karke USER QUESTION ka jawab do.
Agar context mein jawab nahi hai, toh saaf keh do ki mujhe nahi pata.

CONTEXT: {context}
USER QUESTION: {question}
""")

# 3. Step 2: Self-Reflection (AI ab apne hi jawab mein galtiyan dhundega)
reflection_prompt = ChatPromptTemplate.from_template("""
Tumhe niche diye gaye ANSWER ko check karna hai. 
Kya ye answer diye gaye CONTEXT se match karta hai? 
Agar ismein koi aisi baat hai jo context mein nahi likhi (Hallucination), toh use point out karo.

CONTEXT: {context}
ANSWER: {draft_answer}

Sirf galtiyan batao ya likho 'Sahi Hai'.
""")

# 4. Step 3: Final Correction (Galtiyan sudhar kar final jawab)
final_prompt = ChatPromptTemplate.from_template("""
Niche di gayi REFLECTION ka istemal karke DRAFT ANSWER ko sudharo. 
Sirf wahi baatein likho jo CONTEXT mein hain. Jawab ko short aur sachha rakho.

CONTEXT: {context}
DRAFT ANSWER: {draft_answer}
REFLECTION: {reflection}

FINAL CORRECTED ANSWER:
""")

# --- Execution Logic (Kaam kaise karega) ---

def solve_hallucination(user_query, factual_context):
    # Step 1: Pehla Draft
    chain1 = draft_prompt | llm | StrOutputParser()
    draft = chain1.invoke({"context": factual_context, "question": user_query})
    
    # Step 2: Galti dhoondna
    chain2 = reflection_prompt | llm | StrOutputParser()
    reflection = chain2.invoke({"context": factual_context, "draft_answer": draft})
    
    # Step 3: Sudhar kar final result dena
    chain3 = final_prompt | llm | StrOutputParser()
    final_answer = chain3.invoke({
        "context": factual_context, 
        "draft_answer": draft, 
        "reflection": reflection
    })
    
    return final_answer

# --- Testing ---
context_data = "Ramu ne 2025 mein ek naya AI startup shuru kiya jiska naam 'SatyaAI' hai."
query = "Ramu ke startup ka naam kya hai aur use kitni funding mili?"

result = solve_hallucination(query, context_data)
