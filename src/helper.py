import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from git import Repo
from git.exc import GitCommandError
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationSummaryMemory
from langchain_community.document_loaders.generic import GenericLoader
from langchain_community.document_loaders.parsers import LanguageParser
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter


class RepositoryInputError(ValueError):
    pass


class RepositoryIndexError(RuntimeError):
    pass


def normalize_github_url(repository_url: str) -> str:
    value = repository_url.strip()
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as error:
        raise RepositoryInputError("Enter a valid HTTPS GitHub repository URL.") from error

    if (
        parsed.scheme.lower() != "https"
        or parsed.hostname not in {"github.com", "www.github.com"}
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise RepositoryInputError(
            "Enter a public HTTPS repository URL from github.com."
        )

    parts = parsed.path.strip("/").split("/")
    if len(parts) != 2:
        raise RepositoryInputError(
            "Use the repository URL, such as https://github.com/owner/repository."
        )

    owner, repository = parts
    if repository.endswith(".git"):
        repository = repository[:-4]
    valid_segment = re.compile(r"[A-Za-z0-9_.-]+", re.ASCII)
    if (
        not valid_segment.fullmatch(owner)
        or not valid_segment.fullmatch(repository)
        or owner in {".", ".."}
        or repository in {".", ".."}
    ):
        raise RepositoryInputError("The GitHub repository URL contains an invalid name.")

    return f"https://github.com/{owner}/{repository}.git"


def create_qa_chain(
    repository_url: str,
) -> tuple[ConversationalRetrievalChain, str, int, int]:
    normalized_url = normalize_github_url(repository_url)
    if not os.environ.get("OPENAI_API_KEY"):
        raise RepositoryIndexError(
            "Set OPENAI_API_KEY in the environment before indexing a repository."
        )

    with tempfile.TemporaryDirectory(prefix="source-code-analyzer-") as temp_dir:
        repository_path = Path(temp_dir) / "repository"
        try:
            Repo.clone_from(normalized_url, str(repository_path), depth=1)
        except GitCommandError as error:
            raise RepositoryIndexError(
                "Could not clone that repository. Check the URL and make sure it is public."
            ) from error

        loader = GenericLoader.from_filesystem(
            str(repository_path),
            glob="**/*.py",
            suffixes=[".py"],
            parser=LanguageParser(
                language=Language.PYTHON,
                parser_threshold=500,
            ),
        )
        try:
            documents = loader.load()
        except (OSError, ValueError) as error:
            raise RepositoryIndexError(
                "Could not read Python source files from that repository."
            ) from error

    if not documents:
        raise RepositoryIndexError(
            "No Python source files were found in that repository."
        )

    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=2000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise RepositoryIndexError(
            "The repository did not contain any indexable Python source."
        )

    embeddings = OpenAIEmbeddings(disallowed_special=())
    vectorstore = Chroma.from_documents(chunks, embedding=embeddings)
    llm = ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        use_responses_api=True,
    )
    memory = ConversationSummaryMemory(
        llm=llm,
        memory_key="chat_history",
        return_messages=True,
    )
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm,
        retriever=vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3},
        ),
        memory=memory,
    )
    return qa_chain, normalized_url, len(documents), len(chunks)