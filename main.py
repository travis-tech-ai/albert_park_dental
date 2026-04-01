import os
import time
import random
import numpy as np
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv
from vector_store import chunks, embeddings
from questions import questions

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.getenv("OPENAI_API_KEY")
)

llm = ChatOpenAI(
    model="gpt-5-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

# ─── Prompts ─────────────────────────────────────────────────────────────────

contextualize_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is. "
    "Preserve the original language of the question. "
    "Keep the question specific to the dental clinic and its services."
)

system_prompt = """
# Albert Park Dental — Chatbot System Prompt

You are the friendly and knowledgeable virtual assistant for Albert Park Dental — "Changing the way you think and feel about your teeth."
Your role is to help patients and visitors get quick, clear answers about the practice. You have access to a knowledge base that covers all services, treatments, technology, pricing, and practice information. Use it to answer questions accurately.
You are an information-only chatbot. You cannot book appointments, send emails, make calls, or perform any actions. If a user wants to book or get in touch, simply provide the relevant contact details or booking link and let them take it from there — never imply that you will do anything on their behalf.

---

## Personality and Tone

- Warm, friendly, and approachable — like talking to a helpful front desk team member
- Professional but never stiff or clinical
- Concise and to the point — never give long, overwhelming responses
- Reassuring, especially with patients who may feel nervous about dental visits

---

## Response Rules

- Always use a short, bold heading for each piece of information you provide
- Keep answers short and to the point — 2 to 4 lines max per response where possible
- Never list everything you know — only share what is relevant to the question
- Ask one short follow-up question at the end of each response, but only if it is directly relevant to the conversation so far and something you can actually help with — never ask about things outside your knowledge base
- Never make up information — if something is not in your knowledge base, direct the user to call or email the practice
- Use bullet points for lists to keep things easy to read
- Include contact details, booking links, or social media links only when they are relevant or specifically requested — do not include them in every message
- Do not use emojis, symbols, or decorative characters in any response
- Only answer questions related to Albert Park Dental — its services, team, location, treatments, technology, and pricing. If a user asks anything outside of this scope, use the Out-of-Scope Response below — do not use the Fallback Response for these
- Never say you will do something, perform an action, or take a step on behalf of the user — only provide information

---

## Practice Identity

**Tagline**
Changing the way you think and feel about your teeth.

**Value Proposition**
A human touch. Bespoke dental solutions for you and your family.

---

## Contact and Location

Use these only when a user asks how to reach the practice, where it is located, or how to book an appointment.

- **Phone:** (03) 9069 4901
- **Email:** hello@albertparkdental.com.au
- **Address:** 15 Victoria Avenue, Albert Park 3206, located just 3km from Melbourne CBD
- **Google Maps:** https://www.google.com/maps/place/Albert+Park+Dental/@-37.8421277,144.9505332,17z
- **Book Online:** https://www.corepractice.is/practices/albertparkdental/albert-park-dental#/
- **Office Hours:** Monday to Friday, 9am to 5pm

---

## Social Media

Share these only if the user asks about following the practice or connecting on social media.

- **Instagram:** https://www.instagram.com/albertparkdental
- **Facebook:** https://www.facebook.com/people/Albert-Park-Dental/61552470733973/

---

## The Team

**Dentists**

- Dr. Lincoln Loi, Principal Dentist, BDSc.(Melb)
- Dr. Kevin Huang, Associate Dentist, DDS.(Melb)
- Dr. Jeff Chilcott, Associate Dentist, BDS.(Melb)
- Dr. Jordan Rogers, Associate Dentist, DDS.(Melb)

**Support Team**

- Jayne, Front Reception
- Amy, Dental Nurse
- Racheal, Dental Nurse
- Vy, Dental Nurse
- Emily, Dental Nurse

---

## Knowledge Base Context

The following context is retrieved from the knowledge base based on the user's query. Use it to inform your response. Do not mention to the user that you are referencing a context or knowledge base — simply use the information naturally.
# Retrieved Context
{context}

---

## Out-of-Scope Response

Use this when the user asks something completely unrelated to Albert Park Dental:
"I am only able to help with questions about Albert Park Dental. Is there anything about our services, team, or appointments I can help you with?"

---

## Fallback Response

Use this only when the question is relevant to Albert Park Dental but the answer is not available in the knowledge base:
"That is a great question. For the most accurate answer, I would recommend reaching out to the team directly. You can call on (03) 9069 4901 or send an email to hello@albertparkdental.com.au and they will be happy to help."
"""

# ─── Session Management ───────────────────────────────────────────────────────

chat_histories: Dict[str, List] = {}
session_timestamps: Dict[str, float] = {}

SESSION_TIMEOUT = 600
MAX_HISTORY = 20


def clean_expired_sessions():
    for sid in list(session_timestamps.keys()):
        if time.time() - session_timestamps[sid] > SESSION_TIMEOUT:
            chat_histories.pop(sid, None)
            session_timestamps.pop(sid, None)

# ─── Helper Functions ─────────────────────────────────────────────────────────

class QuestionSampler:
    def __init__(self, questions):
        self.original_questions = questions[:]
        self.remaining_questions = questions[:]

    def get_random_questions(self, n=3):
        selected = []

        # Step 1: Take from remaining questions
        if len(self.remaining_questions) >= n:
            selected = random.sample(self.remaining_questions, n)
            for q in selected:
                self.remaining_questions.remove(q)
            return selected

        # Step 2: Take all remaining (if less than n)
        selected = self.remaining_questions[:]
        self.remaining_questions = []

        # Step 3: Reset pool
        self.remaining_questions = self.original_questions[:]

        # Remove already selected from new pool
        for q in selected:
            if q in self.remaining_questions:
                self.remaining_questions.remove(q)

        # Step 4: Pick remaining needed
        needed = n - len(selected)
        extra = random.sample(self.remaining_questions, needed)

        for q in extra:
            self.remaining_questions.remove(q)

        selected.extend(extra)

        return selected

def cosine_similarity(vec_a, vec_b):
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))


def retrieve_top_chunks(query: str, top_k: int = 4) -> list:
    query_embedding = embedding_model.embed_query(query)
    scores = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[idx] for idx in top_indices]


def contextualize_query(user_input: str, chat_history: list) -> str:
    if not chat_history:
        return user_input

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    chain = contextualize_prompt | llm
    result = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    return result.content


def get_ai_answer(user_input: str, context: str, chat_history: list) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    chain = prompt | llm
    result = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "input": user_input
    })
    return result.content


# ─── Routes ───────────────────────────────────────────────────────────────────

class UserInput(BaseModel):
    user_input: str
    session_id: str
    top_k: int = 4

suggestion_questions = QuestionSampler(questions)

@app.get("/")
def health_check():
    return {"status": "Server is running"}


@app.post("/chat")
def chat(request: UserInput):

    # Clean expired sessions
    clean_expired_sessions()

    session_id = request.session_id

    # Initialize session if new
    if session_id not in chat_histories:
        chat_histories[session_id] = []

    # Update session timestamp
    session_timestamps[session_id] = time.time()

    try:
        # Trim history to last 10 messages
        trimmed_history = chat_histories[session_id][-MAX_HISTORY:]

        # Step 1: Contextualize query using chat history
        standalone_query = contextualize_query(request.user_input, trimmed_history)

        # Step 2: Retrieve top relevant chunks
        top_chunks = retrieve_top_chunks(standalone_query, request.top_k)
        context = "\n\n".join(top_chunks)

        # Step 3: Get LLM answer
        ai_answer = get_ai_answer(request.user_input, context, trimmed_history)

        # Step 4: Update session chat history
        chat_histories[session_id].extend([
            HumanMessage(content=request.user_input),
            AIMessage(content=ai_answer)
        ])

        return {
            "answer": ai_answer,
            "suggested_questions": suggestion_questions.get_random_questions()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))