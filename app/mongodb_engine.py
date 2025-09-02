"""Mongodb Client"""
import os
from typing import Dict, List

import dotenv
import pandas as pd
from pymongo import MongoClient
from bson.objectid import ObjectId
import bcrypt
from datetime import datetime, timedelta
from uuid import uuid4

dotenv.load_dotenv()

MONGODB_URL = os.getenv("MONGODB_URL")
if not MONGODB_URL:
    # pylint: disable=broad-exception-raised
    raise Exception("MONGODB_URL is not defined")

DB_NAME = "RAG"
USER_COLLECTION = "User"
EMBEDDING_COLLECTION = "DocumentEmbedding"
DOCUMENT_COLLECTION = "Document"
THREAD_COLLECTION = "Thread"
CHAT_HISTORY_COLLECTION = "ChatHistory"


def normalized_score(df):
    if len(df) == 0:
        df['normalized_score'] = None
        return df
    max_score = max(df['score'])
    min_score = min(df['score'])
    if (max_score-min_score) == 0:
        df['normalized_score'] = df['score']
    else:
        df['normalized_score'] = df['score'].apply(
            lambda x: (x-min_score)/(max_score-min_score))
    return df


columns = ["fileName", "textIdx", "pageLabel", "text", "score"]
df_empty = pd.DataFrame(columns=columns)


def combine_vector_keyword_search(vector_search_results, keyword_search_results, limit: int = 5):

    if len(vector_search_results) == 0 and len(keyword_search_results) == 0:
        return []

    df_keyword_search = pd.DataFrame(keyword_search_results)
    df_vector_search = pd.DataFrame(vector_search_results)

    if len(vector_search_results) == 0:
        results = df_keyword_search.to_dict(orient='records')
        return results

    if len(keyword_search_results) == 0:
        results = df_vector_search.to_dict(orient='records')
        return results

    both_hit_indices = set(df_vector_search[['textIdx']].merge(
        df_keyword_search[['textIdx']])['textIdx'])

    rest_size = limit - len(both_hit_indices)

    df_vector_search = normalized_score(df_vector_search)
    df_keyword_search = normalized_score(df_keyword_search)

    df_hybrid_search = pd.concat([df_keyword_search, df_vector_search])

    df_hybrid_search_1 = df_keyword_search[df_keyword_search['textIdx'].isin(
        both_hit_indices)].copy()

    df_hybrid_search_1['both_hit'] = True
    df_hybrid_search_2 = df_hybrid_search[~df_hybrid_search['textIdx'].isin(
        both_hit_indices)].copy()

    df_hybrid_search_2 = df_hybrid_search_2.sort_values(
        by='normalized_score', ascending=False).head(rest_size)
    df_hybrid_search_2['both_hit'] = False

    df_hybrid_search = pd.concat([df_hybrid_search_1, df_hybrid_search_2])

    results = df_hybrid_search.to_dict(orient='records')

    return results


class MongoDB():
    """_summary_
    """

    def __init__(self) -> None:
        self.client = MongoClient(MONGODB_URL)
        self.db_name = DB_NAME
        self.db = self.client[self.db_name]

    def _hash_password(self, password: str) -> str:
        """Hash a password for storing."""
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(password.encode('utf-8'), salt).decode('utf-8')

    def _check_password(self, stored_hash: str, provided_password: str) -> bool:
        """Verify a stored password against one provided by user."""
        try:
            return bcrypt.checkpw(
                provided_password.encode('utf-8'),
                stored_hash.encode('utf-8')
            )
        except Exception:
            return False

    def register_user(self, user_data: Dict) -> Dict:
        """
        Register a new user with hashed password.
        
        Args:
            user_data: Must include 'email' and 'password'
            
        Returns:
            User data without password
            
        Raises:
            ValueError: If email exists or fields missing
        """
        required_fields = ["email", "password"]
        for field in required_fields:
            if field not in user_data or not user_data[field]:
                raise ValueError(f"{field} is required")

        collection = self.db[USER_COLLECTION]
        
        # Case-insensitive email check
        if collection.find_one({"email": {"$regex": f"^{user_data['email']}$", "$options": "i"}}):
            raise ValueError("Email already registered")

        try:
            # Hash the password before storing
            user_data["password"] = self._hash_password(user_data["password"])
            user_data["createdAt"] = user_data["updatedAt"] = datetime.utcnow()

            result = collection.insert_one(user_data)
            user_data["_id"] = str(result.inserted_id)
            
            # Return user data without sensitive information
            return {
                "_id": user_data["_id"],
                "email": user_data["email"],
                "name": user_data.get("name"),
                "createdAt": user_data["createdAt"]
            }
        
        except Exception as e:
            print(f"{e}")
            raise ValueError("Registration failed. Please try again.")

    def login_user(self, email: str, password: str) -> Dict:
        """
        Authenticate user by verifying password hash.
        
        Returns:
            User data without password if authentication succeeds
            
        Raises:
            ValueError: If authentication fails
        """
        collection = self.db[USER_COLLECTION]
        user = collection.find_one({"email": email})
        
        if not user:
            raise ValueError("Invalid credentials")  # Generic message for security
            
        if not self._check_password(user["password"], password):
            raise ValueError("Invalid credentials")
            
        user["_id"] = str(user["_id"])
        return {k: v for k, v in user.items() if k != "password"}


    def file_exist(self, file_name: str) -> bool:
        collection = self.db[DOCUMENT_COLLECTION]
        results = collection.find_one({"fileName": file_name})
        return results is not None

    def get_all_documents(self, userId: str) -> list:
        collection = self.db[DOCUMENT_COLLECTION]
        documents = collection.find({"userId": userId})  # or {"userId": userId} if that's your field name
        result = []
        for doc in documents:
            doc['_id'] = str(doc['_id'])  # Convert ObjectId to string
            result.append(doc)
        return result


    def insert_document(self, file_name: str, file_path: str, userId: str):
        # if not self.file_exist(file_name):
        collection = self.db[DOCUMENT_COLLECTION]
        collection.insert_one(
            {'fileName': file_name,
             "fileUrl": file_path,
             "userId": userId})

    def insert_embedding(self, doc_meta_list) -> List:
        # if not self.file_exist(file_name):
        collection = self.db[EMBEDDING_COLLECTION]
        collection.insert_many(doc_meta_list)

    def remove(self, document_id: str, document_name: str) -> None:
        # Remove document from the Document collection
        document_collection = self.db[DOCUMENT_COLLECTION]
        document_collection.delete_one({"_id": ObjectId(document_id)})

        # Remove all embeddings with the same file name from the DocumentEmbedding collection
        embedding_collection = self.db[EMBEDDING_COLLECTION]
        embedding_collection.delete_many({"fileName": document_name})

    def vector_search(self, query_vector: List[float],
                      limit: int = 5) -> List[Dict]:

        results = self.db[EMBEDDING_COLLECTION].aggregate([
            {

                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": limit,
                    "limit": limit,
                }

            },
            {

                '$project': {
                    'embedding': 0,
                    "_id": 0,
                    "score": {"$meta": "vectorSearchScore"},
                }

            }

        ])

        return list(results)

    def keyword_search(self, query: str, limit: int = 5) -> List[Dict]:
        search_query = [
            {
                '$search': {
                    'index': 'default',
                    'text': {
                        'query': query,
                        'path': 'text',
                        'fuzzy': {'maxEdits': 2}  # Allow for OCR typos
                    }
                }
            }, 
            {
                '$addFields': {
                    'score': {
                        '$meta': 'searchScore'
                    }
                }
            }, {
                '$project': {
                    'embedding': 0
                }
            }, {
                '$limit': limit
            }
        ]
        results = self.db[EMBEDDING_COLLECTION].aggregate(search_query)
        return list(results)

    def hybrid_search(self, query_vector: List[float], query: str,
                      limit: int = 5) -> List[Dict]:

        """Perform a hybrid search combining vector similarity and keyword search."""
        vector_search_results = self.vector_search(query_vector=query_vector, limit=limit)
        keyword_search_results = self.keyword_search(query=query, limit=limit)

        # Combine results using confidence-based merging
        hybrid_search_results = combine_vector_keyword_search(vector_search_results, keyword_search_results, limit=limit)

        # Attach metadata (e.g., fileName, pageLabel) for each result
        for result in hybrid_search_results:
            result['fileName'] = result.get('fileName', 'Unknown')
            result['pageLabel'] = result.get('pageLabel', 'Unknown')

        return hybrid_search_results

    def get_or_create_thread(self, thread_id: str, user_id: str, question:str) -> str:
        """Get existing thread or create new one if doesn't exist"""
        collection = self.db[THREAD_COLLECTION]
        
        # Try to find existing thread
        existing_thread = collection.find_one({"_id": thread_id})
        if existing_thread:
            return thread_id
        
        # Create new thread if not found
        new_thread = {
            "_id": thread_id,
            "userId": user_id,
            "title": question,
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        collection.insert_one(new_thread)
        return thread_id

    def remove_thread(self, thread_id: str) -> str:
        """
        Remove a thread by its thread_id from THREAD_COLLECTION,
        and remove all related chat records from CHAT_HISTORY_COLLECTION.
        Returns thread_id if deleted, else None.
        """
        thread_collection = self.db[THREAD_COLLECTION]
        chat_collection = self.db[CHAT_HISTORY_COLLECTION]

        # Delete the thread
        thread_result = thread_collection.delete_one({"_id": thread_id})
        if thread_result.deleted_count == 1:
            # Delete all chat records with the same threadId
            chat_collection.delete_many({"threadId": thread_id})
            return thread_id
        else:
            return None  # Or a custom error message

    def add_chat_history(
        self, 
        thread_id: str, 
        role: str, 
        content1: str, 
        content2: str = ""
    ) -> str:
        """Add new chat history record"""
        collection = self.db[CHAT_HISTORY_COLLECTION]
        
        chat_record = {
            "_id": str(uuid4()),
            "threadId": thread_id,
            "role": role,
            "content1": content1,
            "content2": content2,
            "date": datetime.utcnow()
        }
        
        collection.insert_one(chat_record)
        return chat_record["_id"]

    def get_user_threads_and_history(self, user_id: str) -> Dict[str, List]:
        # Get all threads for this user (sorted newest first)
        threads = list(self.db[THREAD_COLLECTION].find(
            {"userId": user_id},
            sort=[("updatedAt", -1)]
        ))
        
        # Convert threads to clean format
        clean_threads = []
        for thread in threads:
            clean_threads.append({
                "threadId": thread["_id"],
                "userId": thread["userId"],
                "title": thread["title"],
                "createdAt": thread["createdAt"],
                "updatedAt": thread["updatedAt"]
            })
        
        # Get all history for these threads
        thread_ids = [t["_id"] for t in threads]
        history = list(self.db[CHAT_HISTORY_COLLECTION].find(
            {"threadId": {"$in": thread_ids}},
            sort=[("date", 1)]  # Oldest first
        ))
        
        # Convert history to clean format
        clean_history = []
        for chat in history:
            clean_history.append({
                "chatId": chat["_id"],
                "threadId": chat["threadId"],
                "role": chat["role"],
                "content1": chat["content1"],
                "content2": chat["content2"],
                "date": chat["date"]
            })
        
        return {
            "threads": clean_threads,
            "history": clean_history
        }