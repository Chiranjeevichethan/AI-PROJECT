import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
from main import app

client = TestClient(app)

@patch('main.ChatEngine')
@patch('main.Recommender')
@patch('main.SessionLocal')
@patch('main.sa.create_engine')
def test_chat_endpoint(mock_engine, mock_session, mock_recommender, mock_chat):
    mock_db = Mock()
    mock_session.return_value = mock_db
    mock_chat_instance = Mock()
    mock_chat.return_value = mock_chat_instance
    mock_chat_instance.chat.return_value = "Hello from bot"

    response = client.post("/chat", json={"user_id": "user1", "message": "Hi"})
    assert response.status_code == 200
    assert response.json() == {"response": "Hello from bot"}

@patch('main.ChatEngine')
@patch('main.Recommender')
@patch('main.SessionLocal')
@patch('main.sa.create_engine')
def test_recommend_endpoint(mock_engine, mock_session, mock_recommender, mock_chat):
    mock_db = Mock()
    mock_session.return_value = mock_db
    mock_rec_instance = Mock()
    mock_recommender.return_value = mock_rec_instance
    mock_rec_instance.suggest.return_value = [{"id": "c1", "title": "Test"}]

    response = client.post("/recommend", json={"user_id": "user1", "preferences": {"budget": "low"}})
    assert response.status_code == 200
    assert response.json() == {"recommendations": [{"id": "c1", "title": "Test"}]}

@patch('main.ChatEngine')
@patch('main.Recommender')
@patch('main.SessionLocal')
@patch('main.sa.create_engine')
def test_feedback_endpoint(mock_engine, mock_session, mock_recommender, mock_chat):
    mock_db = Mock()
    mock_session.return_value = mock_db
    mock_rec_instance = Mock()
    mock_recommender.return_value = mock_rec_instance

    response = client.post("/feedback?user_id=user1&rating=5")
    assert response.status_code == 200
    assert response.json() == {"status": "updated"}
    mock_rec_instance.update_from_feedback.assert_called_once_with("user1", 5)