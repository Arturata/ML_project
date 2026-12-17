"""Shared UltraFeedback response features for regression and pairwise ranking."""
import numpy as np
import re
import unicodedata
from collections import Counter
from nltk.tokenize import sent_tokenize

import nltk
import regex
try:
    sent_tokenize("A sentence.")
except LookupError:
    nltk.download("punkt_tab", raise_on_error=True)

def extract_style_features(text):

    text = text.replace('\r\n', '\n').replace('\r', '\n')

    words = re.findall(r'\b[^\W\d_]+\b', text.lower())

    sentences = sent_tokenize(text)

    paragraphs = [
        p for p in re.split(r'\n\s*\n', text)
        if p.strip()
    ]

    n_chars = len(text)
    n_words = len(words)
    n_sentences = len(sentences)
    n_paragraphs = len(paragraphs)

    word_lengths = [len(w) for w in words]

    sentence_lengths = [
        len(re.findall(r'\b[^\W\d_]+\b', s))
        for s in sentences
    ]

    avg_word_length = (
        np.mean(word_lengths) if n_words else 0
    )

    avg_sentence_length = (
        n_words / n_sentences if n_sentences else 0
    )

    avg_paragraph_length = (
        n_words / n_paragraphs if n_paragraphs else 0
    )

    std_sentence_length = (
        np.std(sentence_lengths) if n_sentences else 0
    )

    code_pattern = r'```[\s\S]*?```|~~~[\s\S]*?~~~'
    code_blocks = re.findall(code_pattern, text)
    n_code_blocks = len(code_blocks)

    markdown_text = re.sub(code_pattern, '', text)
    markdown_text = re.sub(r'`[^`\n]+`', '', markdown_text)

    n_headers = len(re.findall(
        r'(?m)^ {0,3}#{1,6}[ \t]+',
        markdown_text
    ))

    bold_matches = list(re.finditer(
        r'(\*\*|__)(?=\S)(.+?)(?<=\S)\1',
        markdown_text
    ))

    n_bold = len(bold_matches)

    italic_text = re.sub(
        r'(\*\*|__)(?=\S)(.+?)(?<=\S)\1',
        r'\2',
        markdown_text
    )

    n_italic = len(re.findall(
        r'(?<![\w*_])([*_])(?=\S)([^*_\n]+?)(?<=\S)\1(?![\w*_])',
        italic_text
    ))

    n_bullet_items = len(re.findall(
        r'(?m)^[ \t]*[-+*][ \t]+(?=\S)',
        markdown_text
    ))

    n_numbered_items = len(re.findall(
        r'(?m)^[ \t]*\d+[.)][ \t]+(?=\S)',
        markdown_text
    ))

    chars = max(1, n_chars)

    header_density = 1000 * n_headers / chars
    bold_density = 1000 * n_bold / chars
    italic_density = 1000 * n_italic / chars
    bullet_density = 1000 * n_bullet_items / chars
    numbered_density = 1000 * n_numbered_items / chars

    newline_density = 1000 * text.count('\n') / chars

    bold_text_ratio = (
        sum(len(m.group(2)) for m in bold_matches)
        / chars
    )


    n_punctuation = sum(
        unicodedata.category(c).startswith('P')
        for c in text
    )

    punctuation_ratio = n_punctuation / chars

    comma_density = 1000 * text.count(',') / chars
    colon_density = 1000 * text.count(':') / chars

    n_dashes = sum(text.count(c) for c in '-–—')
    dash_density = 1000 * n_dashes / chars

    question_density = 1000 * text.count('?') / chars

    unique_word_ratio = (
        len(set(words)) / n_words
        if n_words else 0
    )

    bigrams = list(zip(words, words[1:]))
    bigram_counts = Counter(bigrams)

    repeated_bigram_ratio = (
        sum(count - 1 for count in bigram_counts.values())
        / len(bigrams)
        if bigrams else 0
    )

    n_uppercase = sum(c.isupper() for c in text)
    n_letters = sum(c.isalpha() for c in text)

    uppercase_ratio = (
        n_uppercase / n_letters
        if n_letters else 0
    )

    digit_ratio = (
        sum(c.isdigit() for c in text) / chars
    )

    return {
        'n_chars': n_chars,
        'n_words': n_words,
        'n_sentences': n_sentences,
        'n_paragraphs': n_paragraphs,
        'avg_word_length': avg_word_length,
        'avg_sentence_length': avg_sentence_length,
        'avg_paragraph_length': avg_paragraph_length,
        'std_sentence_length': std_sentence_length,
        'n_headers': n_headers,
        'n_bold': n_bold,
        'n_italic': n_italic,
        'n_bullet_items': n_bullet_items,
        'n_numbered_items': n_numbered_items,
        'n_code_blocks': n_code_blocks,
        'header_density': header_density,
        'bold_density': bold_density,
        'italic_density': italic_density,
        'bullet_density': bullet_density,
        'numbered_density': numbered_density,
        'newline_density': newline_density,
        'bold_text_ratio': bold_text_ratio,
        'punctuation_ratio': punctuation_ratio,
        'comma_density': comma_density,
        'colon_density': colon_density,
        'dash_density': dash_density,
        'question_density': question_density,
        'unique_word_ratio': unique_word_ratio,
        'repeated_bigram_ratio': repeated_bigram_ratio,
        'uppercase_ratio': uppercase_ratio,
        'digit_ratio': digit_ratio
    }

markup_patterns = {
    "blockquotes": r"(?m)^ {0,3}>",
    "nested_list_items": r"(?m)^(?: {2,}|\t)[ \t]*(?:[-*+]|\d+[.)])[ \t]+",
    "checkboxes": r"(?im)^\s*[-*+] +\[[ x]\]",
    "table_separators": r"(?m)^[ \t]*\|? *:?-{3,}:? *(?:\| *:?-{3,}:? *)+\|?[ \t]*$",
    "links": r"(?<!!)\[[^\]\n]+\]\([^\s)]+\)",
    "images": r"!\[[^\]\n]*\]\([^\s)]+\)",
    "strikethrough": r"~~[^~\n]+~~",
    "horizontal_rules": r"(?m)^ {0,3}(?:-{3,}|\*{3,}|_{3,})[ \t]*$",
}
markup_patterns = {name: re.compile(pattern) for name, pattern in markup_patterns.items()}
fences = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
inline = re.compile(r"`[^`\n]+`")
emoticons = re.compile(r"(?<!\w)[:;=8][-^]?[)(DPp](?!\w)")

emoji_cluster = regex.compile(r"\p{Regional_Indicator}{2}|[0-9#*]\uFE0F?\u20E3|\p{Extended_Pictographic}(?:\uFE0F|\p{Emoji_Modifier})*(?:\u200D\p{Extended_Pictographic}(?:\uFE0F|\p{Emoji_Modifier})*)*")

def extra_features(text):
    prose = fences.sub(" ", text)
    inline_count = len(inline.findall(prose))
    prose = inline.sub(" ", prose)
    counts = {name: len(pattern.findall(prose)) for name, pattern in markup_patterns.items()}
    counts.update({
        "inline_code": inline_count,
        "em_dash": prose.count("—"),
        "en_dash": prose.count("–"),
        "unicode_ellipsis": prose.count("…"),
        "ascii_ellipsis": prose.count("..."),
        "curly_quotes": sum(prose.count(ch) for ch in "“”‘’"),
        "exclamation": prose.count("!"),
        "punct_runs": len(re.findall(r"[!?]{2,}", prose)),
        "emoji": len(emoji_cluster.findall(prose)),
        "ascii_emoticons": len(emoticons.findall(prose)),
    })
    return {f"{name}_per_1k_chars": 1000 * n / max(len(text), 1) for name, n in counts.items()}

opening_patterns = {
    "opening_acknowledgement": r"(?:sure|certainly|of course|absolutely|happy to help)[,!:.]",
    "opening_roadmap": r"(?:here(?: is| are|'s)|let's (?:look|break|walk|start|take))\b",
    "opening_hedge": r"(?:it depends|in general|generally speaking|as an ai|i (?:cannot|can't) (?:provide|verify|access))\b",
}
opening_patterns = {name: re.compile(pattern) for name, pattern in opening_patterns.items()}
summary_pattern = re.compile(r"(?m)^\s*(?:\*{1,2}|#{1,6}\s+)?(?:in summary|in conclusion|to sum up|overall|in short)\b")
followup_pattern = re.compile(r"\b(?:let me know if|feel free to ask|would you like me to|if you have any (?:other |further )?questions)\b")
transition_pattern = re.compile(r"(?m)(?:^|[.!?][ \t]+)[ \t]*(?:however|moreover|furthermore|for example|in addition|on the other hand|that said),")

def formulaic_features(text):
    # Исключаем фрагменты кода и приводим варианты апострофа к одному виду.
    prose = inline.sub(" ", fences.sub(" ", text)).lower().replace("’", "'")
    opening = prose.lstrip(" \t\r\n>*#_")
    lines = [line.strip() for line in prose.splitlines() if line.strip()]
    ending = "\n".join(lines[-3:])[-400:]
    features = {name: int(bool(pattern.match(opening))) for name, pattern in opening_patterns.items()}
    features["opening_question"] = int(opening.split("\n", 1)[0].rstrip().endswith("?"))
    features["closing_summary"] = int(bool(summary_pattern.search(ending)))
    features["closing_followup"] = int(bool(followup_pattern.search(ending)))
    features["transitions_per_1k_chars"] = 1000 * len(transition_pattern.findall(prose)) / max(len(text), 1)
    return features
heading_pattern = re.compile(r"(?m)^ {0,3}#{1,6}[ \t]+(\S[^\n]*)")
list_line_pattern = re.compile(r"^([ \t]*)(?:[-+*]|\d+[.)])[ \t]+(\S.*)")
bold_label_pattern = re.compile(r"^(?:\*\*[^*\n:]+:\*\*|\*\*[^*\n]+\*\*:|__[^_\n:]+:__|__[^_\n]+__:)")
reference_section_pattern = re.compile(r"(?im)^[ \t]*(?:#{1,6}\s+)?(?:\*\*|__)?(?:sources|references|bibliography)(?:\*\*|__)?\s*:?(?:\*\*|__)?[ \t]*$")
citation_pattern = re.compile(r"\[\d+(?:[,\-–]\s*\d+)*\](?!\()")
reference_link_pattern = re.compile(r"(?<!!)\[[^\]\n]+\]\(https?://[^)\s]+\)|https?://[^\s<>\])]+")
word_pattern = re.compile(r"\b[^\W\d_]+\b")
reader_patterns = {
    "you": re.compile(r"\byou\b"),
    "your": re.compile(r"\byour\b"),
    "you_can": re.compile(r"\byou can\b"),
    "you_might_want": re.compile(r"\byou might want to\b"),
}
hedge_pattern = re.compile(r"\b(?:likely|may|might|it depends)\b")
certainty_pattern = re.compile(r"\b(?:definitely|clearly|without a doubt)\b")
paragraph_break = re.compile(r"\n[ \t]*\n")

def structure_features(text):
    # Маскируем код, сохраняя смещения и границы строк.
    prose = fences.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), text)
    prose = inline.sub(lambda match: " " * len(match[0]), prose)
    length = max(len(text), 1)
    headings = list(heading_pattern.finditer(prose))
    paragraphs = [part.strip() for part in paragraph_break.split(prose) if part.strip()]
    paragraph_lengths = [len(word_pattern.findall(part)) for part in paragraphs]
    lines = prose.splitlines(keepends=True)
    nonblank = [line for line in lines if line.strip()]
    first_list_offset = None
    offset = longest_run = run = max_depth = 0
    indents = []
    items = []
    for line in lines:
        item = list_line_pattern.match(line)
        if item:
            if first_list_offset is None:
                first_list_offset = offset
            indent = len(item[1].expandtabs(4))
            while indents and indents[-1] > indent:
                indents.pop()
            if not indents or indents[-1] < indent:
                indents.append(indent)
            max_depth = max(max_depth, len(indents))
            items.append(item[2])
            run += 1
            longest_run = max(longest_run, run)
        else:
            run = 0
            if line.strip() and not line.startswith((" ", "\t")):
                indents.clear()
        offset += len(line)

    heading_names = [" ".join(word_pattern.findall(h[1].lower())) for h in headings]
    prefixes = [tuple(word_pattern.findall(item.lower())[:2]) for item in items]
    prefixes = [prefix for prefix in prefixes if prefix]
    before_heading = prose[:headings[0].start()].strip() if headings else ""
    after_intro = bool(before_heading and word_pattern.search(before_heading)
                       and not paragraph_break.search(before_heading)
                       and not any(list_line_pattern.match(line) for line in before_heading.splitlines()))
    lowered = prose.lower()

    sentences = sent_tokenize(lowered) if prose.strip() else []
    body = " ".join(sentences[1:-1])
    reference_section = reference_section_pattern.search(prose)
    links = list(reference_link_pattern.finditer(prose))
    end_offset = reference_section.start() if reference_section else int(0.8 * len(prose))
    last_line = nonblank[-1].rstrip().rstrip("*_ ").rstrip() if nonblank else ""
    return {
        "first_heading_position": headings[0].start() / length if headings else -1.0,
        "first_list_position": first_list_offset / length if first_list_offset is not None else -1.0,
        "heading_after_intro": int(after_intro),
        "list_line_ratio": len(items) / max(len(nonblank), 1),
        "max_list_depth": max_depth,
        "longest_list_run": longest_run,
        "paragraph_length_std": float(np.std(paragraph_lengths)) if paragraphs else 0.0,
        "single_sentence_paragraph_ratio": sum(len(sent_tokenize(part)) == 1 for part in paragraphs) / max(len(paragraphs), 1),
        **{name + "_per_1k_chars": 1000 * len(pattern.findall(lowered)) / length
           for name, pattern in reader_patterns.items()},
        "closing_question": int(last_line.endswith("?")),
        "hedges_in_body_per_1k_chars": 1000 * len(hedge_pattern.findall(body)) / max(len(body), 1),
        "certainty_in_body_per_1k_chars": 1000 * len(certainty_pattern.findall(body)) / max(len(body), 1),
        "repeated_item_prefix_ratio": (len(prefixes) - len(set(prefixes))) / max(len(items), 1),
        "bold_item_label_ratio": sum(bool(bold_label_pattern.match(item)) for item in items) / max(len(items), 1),
        "repeated_headings": len(heading_names) - len(set(heading_names)),
        "has_reference_section": int(reference_section is not None),
        "numbered_citations": len(citation_pattern.findall(prose)),
        "link_ratio_at_end": sum(link.start() >= end_offset for link in links) / max(len(links), 1),
    }

import tiktoken

encoding = tiktoken.get_encoding('cl100k_base')

def layout_features(text):
    lines = text.splitlines()
    nonblank = [line for line in lines if line.strip()]
    lengths = [len(line.strip()) for line in nonblank]
    normalized = [line.strip() for line in nonblank]
    longest_run = max((len(m[0]) for m in re.finditer(r'(.)\1+', text)), default=int(bool(text)))
    n_tokens = len(encoding.encode_ordinary(text))
    return {
        'n_tokens': n_tokens,
        'chars_per_token': len(text) / max(n_tokens, 1),
        'n_nonblank_lines': len(nonblank),
        'blank_line_ratio': (len(lines) - len(nonblank)) / max(len(lines), 1),
        'max_line_length': max(lengths, default=0),
        'indented_line_ratio': sum(line.startswith((' ', '\t')) for line in nonblank) / max(len(nonblank), 1),
        'repeated_line_ratio': (len(normalized) - len(set(normalized))) / max(len(nonblank), 1),
        'max_char_run': longest_run,
    }

def all_features(text):
    return {**extract_style_features(text), **extra_features(text), **formulaic_features(text),
            **structure_features(text), **layout_features(text)}
