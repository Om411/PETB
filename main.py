import json
import re
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

from database import Base, SessionLocal, engine
import models
from rag_service import get_relevant_context

# Generate database tables automatically on application startup
models.Base.metadata.create_all(bind=engine)


# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def seed_dummy_appointments():
    """Populates database with 5 dummy 'available' appointment slots if table is empty."""
    db = SessionLocal()
    try:
        count = db.query(models.Appointment).count()
        if count == 0:
            dummy_slots = [
                models.Appointment(patient_name=None, date="2026-08-15", time_slot="09:00 AM", doctor_id="DOC-101", status="available"),
                models.Appointment(patient_name=None, date="2026-08-15", time_slot="11:30 AM", doctor_id="DOC-101", status="available"),
                models.Appointment(patient_name=None, date="2026-08-15", time_slot="02:00 PM", doctor_id="DOC-102", status="available"),
                models.Appointment(patient_name=None, date="2026-08-16", time_slot="10:00 AM", doctor_id="DOC-103", status="available"),
                models.Appointment(patient_name=None, date="2026-08-16", time_slot="03:30 PM", doctor_id="DOC-103", status="available"),
            ]
            db.add_all(dummy_slots)
            db.commit()
            print("[Database] Successfully populated database with 5 dummy available appointment slots.")
    except Exception as e:
        print(f"[Warning] Error during database seeding: {e}")
    finally:
        db.close()


app = FastAPI(
    title="Healthcare Triage Bot API",
    description="Backend API for AI-powered Healthcare Triage and Appointment Scheduling with Local RAG & Ollama LLM",
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    seed_dummy_appointments()


# CORS Configuration
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Ollama LLM using qwen2.5:3b model
llm = OllamaLLM(
    model="qwen2.5:3b",
    format="json",
)

# LangChain Prompt Template for Medical Triage Nurse Role
triage_prompt = PromptTemplate(
    input_variables=["context", "symptoms", "language"],
    template="""You are an expert AI medical triage nurse. Your task is to evaluate patient symptoms based strictly on the provided clinical reference guidelines.

CLINICAL REFERENCE GUIDELINES:
{context}

PATIENT REPORTED SYMPTOMS:
{symptoms}

REQUESTED RESPONSE LANGUAGE:
{language}

INSTRUCTIONS:
1. Evaluate the patient's symptoms against the clinical guidelines.
2. Determine the triage severity level. It MUST be one of: "Low", "Moderate", "High", or "Emergency".
3. Formulate a clear, actionable recommendation (e.g., self-care advice, consult a physician within 24-48 hours, or immediate ER / call 911).
4. Write a compassionate, clear response message for the patient in the requested language ({language}).
5. Output your response strictly as a JSON object with the keys "severity", "recommendation", and "response_message". Do not include any codeblock formatting or extra text outside the JSON object.

JSON OUTPUT:
"""
)


def parse_json_response(raw_output: str) -> dict:
    """Helper to extract and parse JSON from LLM output string."""
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()
    return json.loads(cleaned)


# Pydantic Schemas
class ChatRequest(BaseModel):
    message: str = Field(..., description="Symptom description or query from the patient")
    language: str = Field(default="en", description="Language code for the response (e.g. 'en', 'es')")


class ChatResponse(BaseModel):
    severity: str = Field(..., description="Triage severity level: Low, Moderate, High, Emergency")
    recommendation: str = Field(..., description="Actionable recommendation for the patient")
    response_message: str = Field(..., description="Detailed response message generated for the user")
    relevant_context: Optional[List[str]] = Field(default=[], description="Retrieved RAG medical guideline chunks")


class AppointmentSlot(BaseModel):
    id: int = Field(..., description="Unique ID for the slot")
    patient_name: Optional[str] = Field(default=None, description="Name of patient if booked")
    date: str = Field(..., description="Date of the slot (YYYY-MM-DD)")
    time_slot: str = Field(..., description="Time slot (e.g., 10:00 AM)")
    doctor_id: str = Field(..., description="Doctor or provider identifier")
    status: str = Field(default="available", description="Availability status ('available' or 'booked')")

    class Config:
        from_attributes = True


class BookingRequest(BaseModel):
    appointment_id: int = Field(..., description="ID of the appointment slot to book")
    patient_name: str = Field(..., description="Full name of the patient")
    patient_email: Optional[str] = Field(default=None, description="Email address")
    patient_phone: Optional[str] = Field(default=None, description="Phone number")
    notes: Optional[str] = Field(default=None, description="Additional medical notes or reason for visit")


class BookingResponse(BaseModel):
    success: bool = Field(..., description="Whether booking succeeded")
    message: str = Field(..., description="Status message")
    booking_id: Optional[str] = Field(default=None, description="Confirmation booking reference ID")


# API Routes
@app.get("/")
def read_root():
    return {"status": "online", "message": "Healthcare Triage Bot API with Local RAG & Ollama is running"}


@app.post("/api/chat", response_model=ChatResponse)
def handle_chat(request: ChatRequest):
    """
    Triage chatbot endpoint. Accepts patient query/symptoms, performs local RAG context retrieval,
    evaluates using qwen2.5:3b via OllamaLLM as a medical triage nurse, and returns JSON response.
    """
    # 1. Retrieve RAG context chunks matching patient query
    context_chunks = get_relevant_context(request.message, k=3)
    formatted_context = "\n---\n".join(context_chunks) if context_chunks else "No specific guidelines found."

    # 2. Invoke OllamaLLM with medical triage prompt
    try:
        chain = triage_prompt | llm
        raw_result = chain.invoke({
            "context": formatted_context,
            "symptoms": request.message,
            "language": request.language,
        })
        parsed = parse_json_response(raw_result)

        severity = str(parsed.get("severity", "Moderate"))
        recommendation = str(parsed.get("recommendation", "Please consult a healthcare professional."))
        response_message = str(parsed.get("response_message", raw_result))

    except Exception as e:
        print(f"[Warning] Ollama/LLM execution fallback triggered: {e}")
        # Fallback triage evaluation if Ollama service is unreachable or parsing fails
        user_msg_lower = request.message.lower()
        if any(term in user_msg_lower for term in ["thunderclap", "chest pain", "breathing issue", "unconscious", "stroke"]):
            severity = "Emergency"
            recommendation = "Please call 911 or go to the nearest emergency room immediately."
            response_message = f"Your reported symptoms ('{request.message}') require immediate emergency medical evaluation."
        elif any(term in user_msg_lower for term in ["fever", "cough", "headache", "vomiting", "pain"]):
            severity = "Moderate"
            recommendation = "Schedule an appointment with a general practitioner within 24-48 hours."
            response_message = f"Based on your symptoms, physician consultation within 24-48 hours is recommended."
        else:
            severity = "Low"
            recommendation = "Monitor symptoms, rest, and stay hydrated. Consult a doctor if symptoms persist."
            response_message = f"No acute danger detected based on the information provided."

    return ChatResponse(
        severity=severity,
        recommendation=recommendation,
        response_message=response_message,
        relevant_context=context_chunks,
    )


@app.get("/api/appointments/slots", response_model=List[AppointmentSlot])
def get_appointment_slots(db: Session = Depends(get_db)):
    """
    Retrieves all available doctor appointment slots from SQLite database.
    """
    slots = db.query(models.Appointment).filter(models.Appointment.status == "available").all()
    return slots


@app.post("/api/appointments/book", response_model=BookingResponse)
def book_appointment(booking: BookingRequest, db: Session = Depends(get_db)):
    """
    Books an appointment slot for a patient by appointment_id, updating status to 'booked' in SQLite database.
    """
    slot = db.query(models.Appointment).filter(models.Appointment.id == booking.appointment_id).first()

    if not slot:
        raise HTTPException(
            status_code=404,
            detail=f"Appointment slot ID {booking.appointment_id} not found."
        )

    if slot.status != "available":
        raise HTTPException(
            status_code=400,
            detail=f"Appointment slot ID {booking.appointment_id} is already booked."
        )

    # Update slot status to 'booked' and save patient name
    slot.status = "booked"
    slot.patient_name = booking.patient_name

    db.commit()
    db.refresh(slot)

    return BookingResponse(
        success=True,
        message=f"Appointment for '{booking.patient_name}' successfully booked for slot #{slot.id}.",
        booking_id=str(slot.id),
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
