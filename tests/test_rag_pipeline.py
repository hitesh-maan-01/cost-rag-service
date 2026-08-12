from unittest.mock import patch, MagicMock
from app.rag_pipeline import answer_query, NO_CONTEXT_MESSAGE


@patch("app.rag_pipeline.search")
@patch("app.rag_pipeline.embed_query")
def test_no_context_gate_triggers_below_threshold(mock_embed, mock_search):
    mock_embed.return_value = [0.1] * 1536
    low_score_result = MagicMock(score=0.3, payload={"source": "x", "page": 1, "text": "irrelevant"})
    mock_search.return_value = [low_score_result]

    result = answer_query("unrelated question")
    assert result["answer"] == NO_CONTEXT_MESSAGE
    assert result["citations"] == []