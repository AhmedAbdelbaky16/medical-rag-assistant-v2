import re
from dataclasses import dataclass
from typing import Callable

TokenCounter = Callable[[str], int]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass
class Chunk:
    text: str
    token_count: int
    chunk_index: int


def split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _split_long_text_by_words(
    text: str, count_tokens: TokenCounter, max_tokens: int, overlap_tokens: int
) -> list[str]:

    words = text.split()
    if not words:
        return []
    pieces = [] 
    start = 0
    while start < len(words): 
        end = start 

        while end < len(words): 
            trial = " ".join(words[start:end + 1]) 
            if count_tokens(trial) > max_tokens: 
                break
            end += 1

        if end == start:
            end = start + 1

        pieces.append(" ".join(words[start:end]))
        if end == len(words):
            break

        back = end 

        while back > start:
            trial = " ".join(words[back - 1:end]) 
            if count_tokens(trial) > overlap_tokens:
                break
            back-= 1 #back=3

        next_start = back if back > start else end 
        start = next_start
        
    return pieces 

def chunk_section_text(
    text: str,
    count_tokens: TokenCounter,
    target_tokens: int = 300,
    max_tokens: int = 400,
    overlap_tokens: int = 50,
) -> list[Chunk]:


    text = text.strip()
    if not text:
        return []
    
    total_tokens = count_tokens(text)

    if total_tokens <= max_tokens:
        return [Chunk(text=text, token_count=total_tokens, chunk_index=0)]
    
    sentences = split_sentences(text)

    raw_chunks: list[str] = []
    current_sentences: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = count_tokens(sentence)

        if sent_tokens > max_tokens:
            if current_sentences:
                raw_chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_tokens = 0
            raw_chunks.extend(
                _split_long_text_by_words(sentence, count_tokens, max_tokens, overlap_tokens)
                )
            continue

        if current_tokens + sent_tokens > target_tokens and current_sentences: 
            raw_chunks.append(" ".join(current_sentences))
            overlap_sentences: list[str] = []
            overlap_count = 0

            for s in reversed(current_sentences):
                s_tokens = count_tokens(s)
                if overlap_count + s_tokens > overlap_tokens:
                    break
                overlap_sentences.insert(0, s)
                overlap_count += s_tokens

            if overlap_count + sent_tokens > max_tokens: 
                overlap_sentences, overlap_count = [], 0

            current_sentences = overlap_sentences
            current_tokens = overlap_count

        current_sentences.append(sentence)
        current_tokens += sent_tokens

    if current_sentences:
        raw_chunks.append(" ".join(current_sentences))


    return [Chunk(text=c, token_count=count_tokens(c), chunk_index=i) 
            for i, c in enumerate(raw_chunks)
    ]


            















