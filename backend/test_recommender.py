import pytest
from unittest.mock import Mock, patch
from recommender import Recommender

class TestRecommender:
    @patch('recommender.SentenceTransformer')
    def test_init(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        assert rec.db == mock_db
        assert rec.catalog is not None
        assert len(rec.catalog) == 4
        mock_model.assert_called_once_with("all-MiniLM-L6-v2")
        mock_model.return_value.encode.assert_called_once()

    @patch('recommender.SentenceTransformer')
    def test_suggest_happy_path(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        preferences = {"budget": "low", "interests": ["food", "heritage"]}
        result = rec.suggest("user1", preferences)
        assert isinstance(result, list)
        assert len(result) <= 5
        for item in result:
            assert "id" in item
            assert "title" in item
            assert "reason" in item

    @patch('recommender.SentenceTransformer')
    def test_suggest_no_budget(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        preferences = {"interests": ["food"]}
        result = rec.suggest("user1", preferences)
        assert isinstance(result, list)
        assert len(result) > 0

    @patch('recommender.SentenceTransformer')
    def test_suggest_no_interests(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        preferences = {"budget": "mid"}
        result = rec.suggest("user1", preferences)
        assert isinstance(result, list)
        assert len(result) > 0

    @patch('recommender.SentenceTransformer')
    def test_suggest_empty_interests(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        preferences = {"budget": "high", "interests": []}
        result = rec.suggest("user1", preferences)
        assert isinstance(result, list)
        assert len(result) > 0

    @patch('recommender.SentenceTransformer')
    def test_update_from_feedback(self, mock_model):
        mock_db = Mock()
        mock_model.return_value.encode.return_value = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        rec = Recommender(mock_db)
        profile = {"feedback_scores": [4]}
        mock_db.get_profile.return_value = profile
        rec.update_from_feedback("user1", 5)
        mock_db.get_profile.assert_called_once_with("user1")
        mock_db.save_profile.assert_called_once_with("user1", {"feedback_scores": [4, 5]})