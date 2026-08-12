from typing import List, Optional
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_service import get_relevant_context

app = FastAPI(
    title="Healthcare Triage Bot API",
    description="Backend API for AI-powered Healthcare Triage and Appointment Scheduling with Local RAG",
    version="1.0.0",
)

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
    id: str = Field(..., description="Unique ID for the slot")
    doctor_name: str = Field(..., description="Name of the healthcare provider")
    specialty: str = Field(..., description="Specialty of the healthcare provider")
    date: str = Field(..., description="Date of the slot (YYYY-MM-DD)")
    time: str = Field(..., description="Time of the slot (e.g., 10:00 AM)")
    available: bool = Field(default=True, description="Availability status")


class BookingRequest(BaseModel):
    slot_id: str = Field(..., description="ID of the slot to book")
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
    return {"status": "online", "message": "Healthcare Triage Bot API is running"}


@app.post("/api/chat", response_model=ChatResponse)
def handle_chat(request: ChatRequest):
    """
    Triage chatbot endpoint. Accepts patient query/symptoms, performs local RAG context retrieval,
    and returns severity, recommendation, and matched medical guidelines context.
    """
    # 1. Retrieve RAG context chunks matching patient query
    context_chunks = get_relevant_context(request.message, k=3)

    user_msg_lower = request.message.lower()

    if any(term in user_msg_lower for term in ["thunderclap", "chest pain", "breathing issue", "unconscious", "stroke"]):
        severity = "Emergency"
        recommendation = "Please call 911 or go to the nearest emergency room immediately."
        msg = f"Your reported symptoms ('{request.message}') require immediate emergency medical evaluation."
    elif any(term in user_msg_lower for term in ["fever", "cough", "headache", "vomiting", "pain"]):
        severity = "Moderate"
        recommendation = "Schedule an appointment with a general practitioner within 24-48 hours."
        msg = f"Thank you for sharing your symptoms. Based on clinical guidelines, physician consultation is advised."
    else:
        severity = "Low"
        recommendation = "Monitor symptoms, rest, and stay hydrated. Consult a doctor if symptoms persist."
        msg = f"No acute danger detected based on the information provided."

    return ChatResponse(
        severity=severity,
        recommendation=recommendation,
        response_message=msg,
        relevant_context=context_chunks,
    )



@app.get("/api/appointments/slots", response_model=List[AppointmentSlot])
def get_appointment_slots():
    """
    Retrieves available doctor appointment slots.
    """
    mock_slots = [
        AppointmentSlot(
            id="slot-101",
            doctor_name="Dr. Sarah Jenkins",
            specialty="General Medicine",
            date="2026-08-15",
            time="09:00 AM",
            available=True,
        ),
        AppointmentSlot(
            id="slot-102",
            doctor_name="Dr. Sarah Jenkins",
            specialty="General Medicine",
            date="2026-08-15",
            time="11:30 AM",
            available=True,
        ),
        AppointmentSlot(
            id="slot-103",
            doctor_name="Dr. Michael Chang",
            specialty="Cardiology",
            date="2026-08-15",
            time="02:00 PM",
            available=True,
        ),
        AppointmentSlot(
            id="slot-104",
            doctor_name="Dr. Emily Watson",
            specialty="Pediatrics",
            date="2026-08-16",
            time="10:00 AM",
            available=True,
        ),
    ]
    return mock_slots


@app.post("/api/appointments/book", response_model=BookingResponse)
def book_appointment(booking: BookingRequest):
    """
    Books an appointment slot for a patient.
    """
    return BookingResponse(
        success=True,
        message=f"Appointment for {booking.patient_name} successfully booked for slot {booking.slot_id}.",
        booking_id="BK-98421",
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
