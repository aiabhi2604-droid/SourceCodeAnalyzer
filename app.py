import os
import secrets
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from dotenv import load_dotenv
from flask import Flask, current_app, flash, redirect, render_template, request, session, url_for
from openai import OpenAIError
from langchain_classic.chains import ConversationalRetrievalChain

from src.helper import (
    RepositoryIndexError,
    RepositoryInputError,
    create_qa_chain,
)


load_dotenv()

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_urlsafe(32)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

MAX_VISIBLE_MESSAGES = 20


@dataclass
class ChatConversation:
    qa_chain: ConversationalRetrievalChain
    repository_url: str
    document_count: int
    chunk_count: int
    messages: list[dict[str, str]] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock, repr=False)


_conversations: dict[str, ChatConversation] = {}
_conversations_lock = Lock()


def _current_conversation() -> ChatConversation | None:
    conversation_id = session.get("conversation_id")
    if not conversation_id:
        return None
    with _conversations_lock:
        return _conversations.get(conversation_id)


@app.get("/")
def index():
    conversation = _current_conversation()
    messages: list[dict[str, str]] = []
    repository_url = ""
    document_count = 0
    chunk_count = 0

    if conversation:
        with conversation.lock:
            messages = list(conversation.messages)
            repository_url = conversation.repository_url
            document_count = conversation.document_count
            chunk_count = conversation.chunk_count

    return render_template(
        "index.html",
        messages=messages,
        repository_url=repository_url,
        document_count=document_count,
        chunk_count=chunk_count,
        chat_ready=conversation is not None,
    )


@app.post("/repository")
def index_repository():
    repository_url = request.form.get("repository_url", "")
    try:
        qa_chain, normalized_url, document_count, chunk_count = create_qa_chain(
            repository_url
        )
    except RepositoryInputError as error:
        flash(str(error), "error")
        return redirect(url_for("index"))
    except RepositoryIndexError as error:
        current_app.logger.warning("Repository indexing failed: %s", error)
        flash(str(error), "error")
        return redirect(url_for("index"))
    except OpenAIError:
        current_app.logger.exception("OpenAI failed while indexing a repository.")
        flash(
            "OpenAI could not index this repository. Check your API key and account access.",
            "error",
        )
        return redirect(url_for("index"))

    conversation_id = session.get("conversation_id") or uuid4().hex
    session["conversation_id"] = conversation_id
    conversation = ChatConversation(
        qa_chain=qa_chain,
        repository_url=normalized_url,
        document_count=document_count,
        chunk_count=chunk_count,
    )
    with _conversations_lock:
        _conversations[conversation_id] = conversation

    flash(
        f"Indexed {document_count} source documents into {chunk_count} chunks.",
        "success",
    )
    return redirect(url_for("index"))


@app.post("/chat")
def chat():
    question = request.form.get("question", "").strip()
    if not question:
        flash("Enter a question about the repository.", "error")
        return redirect(url_for("index"))

    conversation = _current_conversation()
    if conversation is None:
        flash("Index a GitHub repository before asking a question.", "error")
        return redirect(url_for("index"))

    with conversation.lock:
        try:
            result = conversation.qa_chain.invoke({"question": question})
        except OpenAIError:
            current_app.logger.exception("OpenAI failed while answering a question.")
            flash("OpenAI could not answer that question. Please try again.", "error")
            return redirect(url_for("index"))

        answer = result.get("answer")
        if not isinstance(answer, str):
            current_app.logger.error("The QA chain returned no string answer.")
            flash("The answer service returned an unexpected response.", "error")
            return redirect(url_for("index"))

        conversation.messages.extend(
            (
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            )
        )
        del conversation.messages[:-MAX_VISIBLE_MESSAGES]

    return redirect(url_for("index"))


@app.post("/reset")
def reset():
    conversation_id = session.pop("conversation_id", None)
    if conversation_id:
        with _conversations_lock:
            _conversations.pop(conversation_id, None)
    flash("Conversation cleared.", "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )