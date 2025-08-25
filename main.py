from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Load the models
model_rf = joblib.load("random_forest_model.pkl")
model_award = joblib.load("award.pkl")  # Adjust filename if needed
model_position = joblib.load("position.pkl")  # Position classification model

# Expected columns for random forest model
expected_columns_rf = [
    'highest_value', 'minutes played', 'appearance', 'award', 'assists', 
    'games_injured', 'goals', 'days_injured', 'goals_per_game', 'assists_per_minute', 
    'injury_ratio', 'awards_per_game', 'value_progression'
]

# **IMPORTANT**: The 18 features your award.pkl model expects (adjust as needed)
expected_columns_award = [
    'height', 'age', 'appearance', 'goals', 'assists', 'yellow cards', 'second yellow cards',
    'red cards', 'goals conceded', 'clean sheets', 'minutes played', 'days_injured',
    'games_injured', 'current_value', 'highest_value', 'position_encoded', 'winger', 'position'
]

# Expected columns for position classification model (11 features from notebook)
expected_columns_position = [
    'goals', 'assists', 'winger', 'goals conceded', 'clean sheets', 'minutes played',
    'goal_ratio', 'assist_ratio', 'discipline_score', 'injury_rate', 'value_ratio'
]

# Pydantic schema for Random Forest model
class PlayerFeatures(BaseModel):
    highest_value: float
    minutes_played: float
    appearance: float
    award: float
    assists: float
    games_injured: float
    goals: float
    days_injured: float
    goals_per_game: float
    assists_per_minute: float
    injury_ratio: float
    awards_per_game: float
    value_progression: float

# Pydantic schema for Award model (with alias for keys containing spaces)
class AwardFeatures(BaseModel):
    position: int
    height: float
    age: float
    appearance: int
    goals: float
    assists: float
    yellow_cards: float = Field(alias="yellow cards")
    second_yellow_cards: float = Field(alias="second yellow cards")
    red_cards: float = Field(alias="red cards")
    goals_conceded: float = Field(alias="goals conceded")
    clean_sheets: float = Field(alias="clean sheets")
    minutes_played: int = Field(alias="minutes played")
    days_injured: int = Field(alias="days_injured")
    games_injured: int = Field(alias="games_injured")
    current_value: float = Field(alias="current_value")
    highest_value: float = Field(alias="highest_value")
    position_encoded: int = Field(alias="position_encoded")
    winger: int
    goals_per_game: float = Field(alias="goals_per_game")
    assists_per_game: float = Field(alias="assists_per_game")
    injury_ratio: float = Field(alias="injury_ratio")
    conceded_per_min: float = Field(alias="conceded_per_min")

    class Config:
        allow_population_by_field_name = True
        allow_population_by_alias = True

# Pydantic schema for Position model
class PositionFeatures(BaseModel):
    goals: float
    assists: float
    winger: int
    goals_conceded: float = Field(alias="goals conceded")
    clean_sheets: float = Field(alias="clean sheets")
    minutes_played: int = Field(alias="minutes played")
    appearance: int  # Needed for ratio calculations
    yellow_cards: float = Field(alias="yellow cards")
    red_cards: float = Field(alias="red cards")
    second_yellow_cards: float = Field(alias="second yellow cards")
    games_injured: int = Field(alias="games_injured")
    current_value: float = Field(alias="current_value")
    highest_value: float = Field(alias="highest_value")

    class Config:
        allow_population_by_field_name = True
        allow_population_by_alias = True

# Initialize FastAPI app
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("index.html", "r") as f:
        return f.read()

@app.post("/predict")
def predict(player: PlayerFeatures):
    data = pd.DataFrame([player.dict()])
    data.columns = expected_columns_rf
    prediction = model_rf.predict(data)
    return {"predicted_current_value": prediction[0]}

@app.post("/predict_award")
def predict_award(features: AwardFeatures):
    # Convert input JSON to DataFrame with aliases (keys with spaces)
    data = pd.DataFrame([features.dict(by_alias=True)])
    
    # Filter columns to keep only those expected by the model (exact order)
    data = data[expected_columns_award]
    
    prediction = model_award.predict(data)
    return {"predicted_award_class": int(prediction[0])}

@app.post("/predict_position")
def predict_position(features: PositionFeatures):
    # Convert input to dictionary
    data_dict = features.dict(by_alias=True)
    
    # Calculate derived features as in the notebook
    appearance = data_dict.get("appearance", 1)
    minutes_played = data_dict.get("minutes played", 1)
    
    goal_ratio = data_dict["goals"] / (appearance + 1)
    assist_ratio = data_dict["assists"] / (appearance + 1)
    discipline_score = (data_dict["yellow cards"] + data_dict["red cards"] + data_dict["second yellow cards"]) / (appearance + 1)
    injury_rate = data_dict["games_injured"] / (minutes_played + 1)
    value_ratio = data_dict["current_value"] / (data_dict["highest_value"] + 1)
    
    # Create feature vector in exact order expected by model
    feature_data = {
        'goals': data_dict["goals"],
        'assists': data_dict["assists"],
        'winger': data_dict["winger"],
        'goals conceded': data_dict["goals conceded"],
        'clean sheets': data_dict["clean sheets"],
        'minutes played': data_dict["minutes played"],
        'goal_ratio': goal_ratio,
        'assist_ratio': assist_ratio,
        'discipline_score': discipline_score,
        'injury_rate': injury_rate,
        'value_ratio': value_ratio
    }
    
    # Convert to DataFrame
    data = pd.DataFrame([feature_data])
    data.columns = expected_columns_position
    
    # Make prediction
    prediction = model_position.predict(data)
    
    # Map prediction to position group (0: Attack, 1: Defender, 2: Goalkeeper, 3: Midfield)
    position_mapping = {0: "Attack", 1: "Defender", 2: "Goalkeeper", 3: "Midfield"}
    predicted_position = position_mapping.get(int(prediction[0]), "Unknown")
    
    return {"predicted_position": predicted_position, "position_class": int(prediction[0])}
