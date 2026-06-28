"""
Vector Store for WorldCup Oracle RAG System.
Uses ChromaDB (free, local) for semantic retrieval of match summaries,
news articles, and contextual information about teams/players.
Implements Parent Document Retrieval and Contextual Compression patterns.
"""
import json
import os
import csv
import hashlib
from typing import List, Dict, Optional

import hashlib
import numpy as np
import chromadb
from chromadb.config import Settings
from chromadb import EmbeddingFunction, Embeddings


class LightweightHashEmbedding(EmbeddingFunction):
    """
    Offline embedding function using TF-IDF-inspired hash vectorization.
    Avoids external model downloads; suitable for development and demo use.
    For production: replace with OpenAI/Cohere/Voyage embeddings.
    """
    DIM = 512

    def name(self) -> str:
        return "lightweight_hash_embedding"

    def __call__(self, input: list[str]) -> Embeddings:
        results = []
        for text in input:
            tokens = text.lower().split()
            vec = np.zeros(self.DIM)
            for i, token in enumerate(tokens[:80]):
                # Positional + token hash for crude but consistent embedding
                h1 = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM
                h2 = int(hashlib.sha256(token.encode()).hexdigest(), 16) % self.DIM
                weight = 1.0 / (np.log(i + 2))  # IDF-like decay
                vec[h1] += weight
                vec[h2] += weight * 0.5
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            results.append(vec.tolist())
        return results

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "chroma_db")

class MatchVectorStore:
    """
    ChromaDB-backed vector store for semantic search over:
    1. Historical match summaries (parent documents)
    2. News snippets (contextual soft factors)
    3. Team/player profiles
    """

    def __init__(self, persist_directory: str = CHROMA_DIR):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self._ef = LightweightHashEmbedding()
        self.matches_col = self._get_or_create("match_summaries_v2")
        self.news_col = self._get_or_create("news_context_v2")
        self.profiles_col = self._get_or_create("team_profiles_v2")

    def _get_or_create(self, name: str):
        try:
            return self.client.get_collection(name, embedding_function=self._ef)
        except Exception:
            return self.client.create_collection(
                name=name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"}
            )

    def _doc_id(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:12]

    def ingest_matches(self, csv_path: str, limit: int = 500):
        """
        Ingest match history as richly-formatted document chunks.
        Each document is a self-contained match summary with metadata filters.
        """
        documents, metadatas, ids = [], [], []

        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= limit:
                    break
                home, away = row["home_team"], row["away_team"]
                hs, as_ = row["home_score"], row["away_score"]
                doc_text = (
                    f"Match: {home} vs {away} | "
                    f"Date: {row['date']} | "
                    f"Score: {home} {hs} - {as_} {away} | "
                    f"Tournament: {row['tournament']} | "
                    f"Venue type: {'Neutral' if row.get('neutral','0')=='1' else 'Home/Away'}"
                )
                meta = {
                    "home_team": home,
                    "away_team": away,
                    "date": row["date"],
                    "tournament": row["tournament"],
                    "home_score": int(hs),
                    "away_score": int(as_),
                }
                doc_id = self._doc_id(doc_text)
                documents.append(doc_text)
                metadatas.append(meta)
                ids.append(doc_id)

        # Batch upsert
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            self.matches_col.upsert(
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size],
            )
        return len(documents)

    def ingest_news(self, news_items: List[Dict]):
        """
        Ingest news articles/snippets about teams, injuries, and context.
        Each item: {team, headline, body, date, tags}
        """
        documents, metadatas, ids = [], [], []
        for item in news_items:
            doc_text = f"{item['headline']}. {item.get('body', '')} [Source: {item.get('source', 'Unknown')}]"
            meta = {
                "team": item.get("team", ""),
                "date": item.get("date", ""),
                "tags": ",".join(item.get("tags", [])),
            }
            documents.append(doc_text)
            metadatas.append(meta)
            ids.append(self._doc_id(doc_text))

        if documents:
            self.news_col.upsert(documents=documents, metadatas=metadatas, ids=ids)
        return len(documents)

    def ingest_team_profiles(self, meta_path: str, players_path: str):
        """Ingest team and player profiles as searchable documents."""
        with open(meta_path) as f:
            teams = json.load(f)
        with open(players_path) as f:
            players = json.load(f)

        documents, metadatas, ids = [], [], []
        for team, info in teams.items():
            player_info = ""
            if team in players:
                key_p = players[team][:3]
                player_info = " Key players: " + ", ".join(
                    f"{p['name']} (rating {p['overall_rating']}, {p['injury_status']})"
                    for p in key_p
                )
            doc = (
                f"Team: {team} | ELO: {info['elo_rating']} | "
                f"FIFA Ranking: {info['fifa_ranking']} | "
                f"Confederation: {info['confederation']} | "
                f"World Cup Titles: {info['world_cup_titles']} | "
                f"Recent Form: {info['recent_form']} | "
                f"Avg Squad Age: {info['avg_age_squad']}.{player_info}"
            )
            documents.append(doc)
            metadatas.append({"team": team, "confederation": info["confederation"]})
            ids.append(self._doc_id(doc))

        self.profiles_col.upsert(documents=documents, metadatas=metadatas, ids=ids)
        return len(documents)

    def search_matches(self, query: str, team_a: str = None, team_b: str = None, n: int = 10) -> List[Dict]:
        """
        Semantic search with optional metadata pre-filtering by team names.
        Implements self-query pattern: filter first, then semantic rank.
        """
        where = None
        if team_a and team_b:
            where = {"$or": [
                {"home_team": {"$in": [team_a, team_b]}},
                {"away_team": {"$in": [team_a, team_b]}},
            ]}

        results = self.matches_col.query(
            query_texts=[query],
            n_results=min(n, self.matches_col.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"]
        )
        return self._format_results(results)

    def search_news(self, query: str, team: str = None, n: int = 5) -> List[Dict]:
        """Search news context with optional team filter."""
        count = self.news_col.count()
        if count == 0:
            return []
        where = {"team": team} if team else None
        results = self.news_col.query(
            query_texts=[query],
            n_results=min(n, count),
            where=where,
            include=["documents", "metadatas", "distances"]
        )
        return self._format_results(results)

    def search_profiles(self, query: str, n: int = 3) -> List[Dict]:
        count = self.profiles_col.count()
        if count == 0:
            return []
        results = self.profiles_col.query(
            query_texts=[query],
            n_results=min(n, count),
            include=["documents", "metadatas", "distances"]
        )
        return self._format_results(results)

    def contextual_compress(self, documents: List[Dict], top_k: int = 3) -> List[Dict]:
        """
        Contextual Compression: Filter out low-relevance (high distance) documents
        and return only the top_k most semantically relevant results.
        """
        sorted_docs = sorted(documents, key=lambda x: x.get("distance", 1.0))
        return sorted_docs[:top_k]

    def _format_results(self, results) -> List[Dict]:
        output = []
        if not results or not results.get("documents"):
            return output
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results.get("distances", [[]])[0]
        for i, doc in enumerate(docs):
            output.append({
                "document": doc,
                "metadata": metas[i] if i < len(metas) else {},
                "distance": round(dists[i], 4) if i < len(dists) else 1.0,
                "relevance": round(1 - (dists[i] if i < len(dists) else 1.0), 4),
            })
        return output

    def get_stats(self) -> Dict:
        return {
            "match_summaries": self.matches_col.count(),
            "news_items": self.news_col.count(),
            "team_profiles": self.profiles_col.count(),
        }
