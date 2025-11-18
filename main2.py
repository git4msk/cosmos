from fastapi import FastAPI, HTTPException
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from dotenv import load_dotenv
import os

# ML / Data Tools
import random
import numpy as np
import pandas as pd
from faker import Faker
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use('Agg')  # for saving plots on server
import matplotlib.pyplot as plt

# Load environment variables
load_dotenv()

CONN_STRING = os.getenv("COSMOS_CONN_STRING")
DB_NAME = os.getenv("DB_NAME")
COLL_NAME = os.getenv("COLLECTION")

app = FastAPI()
client = AsyncIOMotorClient(CONN_STRING, tls=True, tlsAllowInvalidCertificates=True)
db = client[DB_NAME]
collection = db[COLL_NAME]

faker = Faker()

# Helper to fix Mongo _id
def fix_id(doc):
    doc["id"] = str(doc["_id"])
    del doc["_id"]
    return doc

 
# Generate 100 sample records with some missing prices
 
def generate_sample_data():
    categories = ["Electronics", "Clothing", "Home", "Sports", "Books"]
    data = []

    for _ in range(100):
        price = round(random.uniform(5, 200), 2)

        if random.random() < 0.2:  # 20% missing price
            price = None

        product = {
            "name": faker.word().capitalize() + " " + faker.word().capitalize(),
            "category": random.choice(categories),
            "price": price,
            "inStock": random.choice([True, False])
        }

        data.append(product)

    return data
# Create graphs of missing values 
def create_missing_value_graph(before_missing, after_missing):
    plt.figure(figsize=(6, 4))
    labels = ["Before Cleaning", "After Cleaning"]
    values = [before_missing, after_missing]

    plt.bar(labels, values)
    plt.title("Missing Price Values Before vs After Cleaning")
    plt.xlabel("Stage")
    plt.ylabel("Count of Missing Prices")

    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/missing_values.png")
    plt.close()

# Predict missing values + fill mean
def clean_and_predict(records):
    df = pd.DataFrame(records)

    before_missing = df["price"].isnull().sum()

    df["category_encoded"] = df["category"].astype("category").cat.codes

    df_known = df[df["price"].notnull()]
    df_missing = df[df["price"].isnull()]

    if len(df_missing) > 0 and len(df_known) > 5:
        model = LinearRegression()
        model.fit(df_known[["category_encoded"]], df_known["price"])

        predicted = model.predict(df_missing[["category_encoded"]])
        df.loc[df["price"].isnull(), "price"] = predicted

    df["price"].fillna(df["price"].mean(), inplace=True)

    after_missing = df["price"].isnull().sum()

    create_missing_value_graph(before_missing, after_missing)

    return df.drop(columns=["category_encoded"]).to_dict(orient="records")

@app.get("/")
async def root():
    return {"message": "Cosmos App running"}

 
# CRUD API
 
@app.post("/products")
async def create_product(product: dict):
    result = await collection.insert_one(product)
    return {"id": str(result.inserted_id)}

@app.get("/products")
async def read_products():
    cursor = await collection.find().to_list(1000)
    return [fix_id(p) for p in cursor]

@app.get("/products/{id}")
async def get_product(id: str):
    product = await collection.find_one({"_id": ObjectId(id)})
    if not product:
        raise HTTPException(404, "Product not Found")
    return fix_id(product)

@app.put("/products/{id}")
async def update_product(id: str, data: dict):
    result = await collection.update_one(
        {"_id": ObjectId(id)},
        {"$set": data}
    )
    if result.modified_count == 0:
        raise HTTPException(404, "Product not Found")
    return {"message": "Updated"}

@app.delete("/products/{id}")
async def delete_product(id: str):
    result = await collection.delete_one({"_id": ObjectId(id)})
    if result.deleted_count == 0:
        raise HTTPException(404, "Product not Found")
    return {"message": "Deleted Successfully"}

 
# Main Feature: Generate → Clean → Insert 100 records
 
@app.post("/generate-data")
async def generate_data():
    raw_data = generate_sample_data()
    cleaned = clean_and_predict(raw_data)

    result = await collection.insert_many(cleaned)

    return {
        "inserted_count": len(result.inserted_ids),
        "graph_url": "/plots/missing_values",
        "message": "100 products generated, cleaned using ML, and inserted"
    }

 
# Serve the missing value graph
from fastapi.responses import FileResponse

@app.get("/plots/missing_values")
async def plot_missing_values():
    file_path = "plots/missing_values.png"
    if not os.path.exists(file_path):
        raise HTTPException(404, "Graph not found. Run /generate-data first.")
    return FileResponse(file_path)