import os
from uuid import uuid4
from openai import OpenAI
import dotenv
import uvicorn
import boto3
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

# pylint:disable=relative-beyond-top-level
from .processor import PDFToSentenceEmbedding
from .mongodb_engine import MongoDB
from .payload import PayLoad
# pylint:disable=no-name-in-module
from . import utils
from loguru import logger
from pydantic import BaseModel

from fastapi.security import OAuth2PasswordBearer
from datetime import datetime, timedelta
import jwt
from typing import Optional

class UserRegister(BaseModel):
    email: str
    password: str
    name: Optional[str] = None

class UserLogin(BaseModel):
    email: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str
    user: dict

class UserIdRequest(BaseModel):
    user_id: str

class ThreadIdRequest(BaseModel):
    thread_id: str

# Add these configurations after your other constants
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-secret-key-here")  # Change in production!
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

class Document(BaseModel):
    document_id: str
    document_name: str

dotenv.load_dotenv()

embedding_generator = PDFToSentenceEmbedding()
mongo_db_engine = MongoDB()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # for OpenAI API calls

app = FastAPI()

origins = [
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


PREFIX = "/apis"

s3 = boto3.client('s3')

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def upload_file_to_s3(file_path, object_name):
    try:
        s3.upload_file(file_path, "cloudfront-aws-bucket",
                       os.path.join("rag-documents", object_name))
    # pylint: disable=broad-exception-caught
    except Exception as e:
        logger.warning(
            f"Error uploading file '{file_path}' to S3 bucket {str(e)}")

@app.post(f"{PREFIX}/register", response_model=dict)
async def register(user: UserRegister):
    try:
        # Prepare user data
        user_data = {
            "email": user.email,
            "password": user.password,  # Will be hashed in register_user
            "name": user.name,
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        
        # Use MongoDB register_user method
        registered_user = mongo_db_engine.register_user(user_data)
        
        # Create token for immediate login
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = jwt.encode(
            {
                "sub": user.email,
                "exp": datetime.utcnow() + access_token_expires
            },
            SECRET_KEY,
            algorithm=ALGORITHM
        )
        
        return {
            "message": "User registered successfully",
            "user_id": registered_user["_id"],
            "email": registered_user["email"],
            "access_token": access_token,
            "token_type": "bearer"
        }
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Registration failed. Please try again."
        )

@app.post(f"{PREFIX}/login", response_model=Token)
async def login(user: UserLogin):
    try:
        # Use your existing MongoDB login_user method
        authenticated_user = mongo_db_engine.login_user(user.email, user.password)
        
        # Create access token
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": user.email},
            expires_delta=access_token_expires
        )
        
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "user": {
                "email": authenticated_user["email"],
                "name": authenticated_user.get("name", ""),
                "user_id": authenticated_user["_id"]
            }
        }
    
    except ValueError as e:
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post(f"{PREFIX}/ingest")
async def ingest_file(file: UploadFile = File(...), userId: str = Form(...)):
    try:
        if not mongo_db_engine.file_exist(file_name=file.filename):
            save_file_path = utils.save_file(file=file)
            # upload_file_to_s3(save_file_path, file.filename)
            cloudinary_url = utils.upload_file_to_cloudinary(save_file_path, file_name=file.filename)
            doc_meta_list = embedding_generator(save_file_path, userId)
            mongo_db_engine.insert_embedding(doc_meta_list)
            mongo_db_engine.insert_document(file_name=file.filename, file_path=cloudinary_url, userId=userId)
            os.remove(save_file_path)

            return {"message":
                    f"The file: {file.filename} has been successfully ingested and processed!"}

        return {"message":
                f"The file: {file.filename} has been ingested and processed before!"}

    # pylint: disable=broad-exception-caught
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post(f"{PREFIX}/remove")
async def remove_document(document: Document):
    try:
        mongo_db_engine.remove(document.document_id, document.document_name)
        utils.delete_file_from_cloudinary(document.document_name)
        return {"message": "Document removed successfully"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post(f"{PREFIX}/documents")
async def get_documents(request: UserIdRequest):
    print(f"Number of filtered results: {request}")
    try:
        documents = mongo_db_engine.get_all_documents(userId=request.user_id)
        if not documents:
            return {"message":
                    f"No Documents Found"}

        return JSONResponse(content=jsonable_encoder(documents))

    # pylint: disable=broad-exception-caught
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

def retrieve(question: str, file_name: str):
    query_vector = embedding_generator.model.encode(question).tolist()
    results = mongo_db_engine.vector_search(
        query_vector=query_vector, file_name=file_name)
    return results

def filter_results_by_confidence(retrieved_results, min_score=0.8):
    """Filter results based on a minimum confidence score."""
    return [result for result in retrieved_results if result.get("score", 0) >= min_score]

def call_openai_directly(question: str) -> str:
    try:
        completion = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {"role": "system", "content": "You are a helpful assistant with access to general knowledge."},
                {"role": "user", "content": question}
            ],
            temperature=0,
            stream=False
        )
        return completion.choices[0].message.content
    except Exception as e:
        logger.error(f"Error querying OpenAI directly: {str(e)}")
        return None


@app.post(f"{PREFIX}/retrieval_generate")
async def retrieval_generate(pay_load: PayLoad):
    try:
        if not pay_load.threadId:
            pay_load.threadId = str(uuid4())
        
        # Get or create thread (assuming userId is in payload)
        mongo_db_engine.get_or_create_thread(
            thread_id=pay_load.threadId,
            user_id=pay_load.userId,
            question=pay_load.question
        )
        
        # Add user's question to chat history
        mongo_db_engine.add_chat_history(
            thread_id=pay_load.threadId,
            role="user",
            content1=pay_load.question,
            content2=""
        )
        # Step 1: Determine the context
        if pay_load.question:
            context = pay_load.question
        else:
            context = pay_load.context

        # Step 2: Generate query vector and perform hybrid search
        query_vector = embedding_generator.get_embeddings([context])[0]
            
        retrieved_results = mongo_db_engine.hybrid_search(
            query_vector=query_vector, query=context, limit=30
        )

        # Step 3: Filter results based on confidence threshold
        filtered_results = filter_results_by_confidence(retrieved_results, min_score=0.5)
        print(f"Number of filtered results: {len(filtered_results)}")


        # Step 4: Sort filtered results by score in descending order
        sorted_results = sorted(filtered_results, key=lambda x: x.get("score", 0), reverse=True)

        # Step 5: Get the best document-based result (if available)
        if sorted_results:
            # If results exist, process the document-based answer
            best_result = sorted_results[0]
            page_number = best_result.get("pageLabel", "Unknown")
            source_file = best_result.get("fileName", "Unknown")

            # Generate document-based answer
            prompt = utils.generate_prompt(sorted_results)
            document_completion = client.chat.completions.create(
                model='gpt-4o-mini',
                messages=[
                    {'role': 'system', 'content': prompt},
                    {"role": "user", "content": pay_load.question}
                ],
                temperature=0,
                stream=False
            )
            document_answer = document_completion.choices[0].message.content
        else:
            # If no results, set document_answer to null and skip GPT processing
            document_answer = "Odpowiedź: Nie znaleziono odpowiedzi w dokumencie.\nNumer strony: Nieznany\nPlik źródłowy: Nieznany"
            page_number = "Unknown"
            source_file = "Unknown"

        # Step 6: Fallback to external knowledge (AI model)
        external_answer = call_openai_directly(pay_load.question)

        mongo_db_engine.add_chat_history(
            thread_id=pay_load.threadId,
            role="assistant",
            content1=document_answer,
            content2=external_answer
        )

        # Step 7: Combine results and return the response
        return {
            "context": pay_load.context,
            "question": pay_load.question,
            "document_answer": document_answer,
            "external_answer": external_answer,
            "uuid": str(uuid4())
        }

    except Exception as e:
        print(f"Error in retrieval_generate: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

@app.post(f"{PREFIX}/user_chat_data")
async def get_user_chat_data(request: UserIdRequest):
    print(f"here ise data {request.user_id}")
    try:
        data = mongo_db_engine.get_user_threads_and_history(request.user_id)
        return {
            "success": True,
            "threads": data["threads"],
            "history": data["history"],
            "thread_count": len(data["threads"]),
            "history_count": len(data["history"])
        }
    except Exception as e:
        print(f"Error getting user chat data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post(f"{PREFIX}/remove_thread")
async def get_user_chat_data(request: ThreadIdRequest):
    print(f"here ise data {request.thread_id}")
    try:
        data = mongo_db_engine.remove_thread(request.thread_id)
        return {
            "success": True,
        }
    except Exception as e:
        print(f"Error getting user chat data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
start_time = datetime.utcnow()
start_time = start_time.strftime(DATE_FORMAT)


@app.get(f"{PREFIX}/health_check")
async def health_check():
    """_summary_

    Returns:
        _type_: _description_
    """
    response = f"The server is up since {start_time}"
    return {"message": response, "start_uct_time": start_time}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
