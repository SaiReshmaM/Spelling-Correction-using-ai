import sys
import time
import random
import re
from collections import defaultdict

# ---------------------------- Utilities -------------------------------------

def normalize(word: str) -> str:
    """Normalize a romanized Indic word into a simpler form.
    Steps: lowercase, remove non-alphas, collapse repeated letters, map vowel
    clusters to canonical vowels, strip leading/trailing spaces.
    """
    w = word.strip().lower()
    # Keep only letters a-z
    w = re.sub(r'[^a-z]', '', w)
    if not w:
        return ''

    # common multi-letter sequences -> canonical (handles RAAM -> ram, Aum -> aam)
    # Map some known clusters first
    # Order matters (longer first)
    replacements = [
        (r'au', 'au'), # keep au (Aum -> aum -> aam later via vowel mapping)
        (r'oo', 'u'),
        (r'aa', 'a'),
        (r'ae', 'e'),
        (r'ei', 'i'),
        (r'ie', 'i'),
        (r'ou', 'o'),
    ]
    for pat, repl in replacements:
        w = re.sub(pat, repl, w)

    # Collapse repeated characters: go from 'baaad' -> 'bad'
    w = re.sub(r'(\w)\1+', r'\1', w)

    # Vowel canonicalization: map any vowel to a single symbol to help phonetic group
    # Here we map 'e', 'i' -> 'i'; 'o', 'u' -> 'u'; keep 'a' as 'a'
    # But we still keep original for final ranking.
    w = list(w)
    for i, ch in enumerate(w):
        if ch in 'ei':
            w[i] = 'i'
        elif ch in 'ou':
            w[i] = 'u'
        # 'a' stays 'a', consonants unchanged
    w = ''.join(w)

    return w


def phonetic_code(word: str) -> str:
    """A simple phonetic fingerprint for romanized Indic words.
    - Lowercase
    - Remove vowels (after mapping them) except preserve first vowel
    - Collapse duplicate letters
    This is intentionally simple but helps group similar-sounding words.
    """
    w = word.strip().lower()
    w = re.sub(r'[^a-z]', '', w)
    if not w:
        return ''

    # Map vowels to canonical small set
    mapped = []
    for ch in w:
        if ch in 'aeiou':
            mapped.append('a' if ch == 'a' else ('i' if ch in 'ei' else 'u'))
        else:
            mapped.append(ch)
    s = ''.join(mapped)

    # Keep the first vowel, then remove all vowels (so consonant skeleton remains)
    # but to avoid collapsing too much, we'll keep consonants and one vowel marker in front.
    first_vowel_idx = next((i for i,c in enumerate(s) if c in 'aiu'), None)
    if first_vowel_idx is None:
        core = s
    else:
        core = s[:first_vowel_idx] + 'V' + ''.join(ch for ch in s[first_vowel_idx+1:] if ch not in 'aiu')

    # collapse duplicates
    core = re.sub(r'(\w)\1+', r'\1', core)
    return core


# ---------------------------- Levenshtein ----------------------------------

def levenshtein(a: str, b: str) -> int:
    """Iterative Levenshtein distance (memory optimized)"""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    # ensure a is the shorter
    if len(a) > len(b):
        a, b = b, a

    previous = list(range(len(a) + 1))
    for i, cb in enumerate(b, start=1):
        current = [i] + [0] * len(a)
        for j, ca in enumerate(a, start=1):
            insertions = previous[j] + 1
            deletions = current[j-1] + 1
            substitutions = previous[j-1] + (0 if ca == cb else 1)
            current[j] = min(insertions, deletions, substitutions)
        previous = current
    return previous[-1]


# ---------------------------- BK-tree --------------------------------------

class BKNode:
    def __init__(self, key, original):
        self.key = key
        self.original = [original]  # keep list in case different originals map to same key
        self.children = {}

class BKTree:
    def __init__(self, distance_fn):
        self.distance = distance_fn
        self.root = None

    def add(self, key, original):
        if self.root is None:
            self.root = BKNode(key, original)
            return
        node = self.root
        while True:
            d = self.distance(key, node.key)
            if d == 0:
                node.original.append(original)
                return
            child = node.children.get(d)
            if child is not None:
                node = child
            else:
                node.children[d] = BKNode(key, original)
                return

    def query(self, key, max_dist):
        """Return list of (node_key, originals, distance) within max_dist"""
        if self.root is None:
            return []
        candidates = [self.root]
        results = []
        while candidates:
            node = candidates.pop()
            d = self.distance(key, node.key)
            if d <= max_dist:
                results.append((node.key, node.original, d))
            low = d - max_dist
            high = d + max_dist
            for dist_child, child in node.children.items():
                if low <= dist_child <= high:
                    candidates.append(child)
        return results


# --------------------------- Main correction -------------------------------

class SpellCorrector:
    def __init__(self, reference_words):
        # Keep originals
        self.reference = list(dict.fromkeys(reference_words))

        # Build maps: normalized -> list of originals, phonetic -> list
        self.norm_map = defaultdict(list)
        self.phon_map = defaultdict(list)
        for w in self.reference:
            n = normalize(w)
            p = phonetic_code(w)
            if n:
                self.norm_map[n].append(w)
            if p:
                self.phon_map[p].append(w)

        # Build BK-tree on normalized keys for fast fuzzy search
        self.bk = BKTree(levenshtein)
        for n in self.norm_map:
            # add first original as representative
            self.bk.add(n, self.norm_map[n][0])

    def candidates(self, word, max_norm_dist=2):
        # Return candidate originals from dictionary
        n = normalize(word)
        p = phonetic_code(word)
        results = []
        if n:
            q = self.bk.query(n, max_norm_dist)
            for node_key, originals, d in q:
                # add all originals that share this normalized key
                results.extend(self.norm_map.get(node_key, originals))
        # Also include phonetic matches directly
        if p in self.phon_map:
            results.extend(self.phon_map[p])
        # deduplicate while preserving order
        seen = set()
        out = []
        for cand in results:
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
        return out

    def rank(self, original_word, candidate_word):
        """Return a score where lower is better. Combines:
        - Levenshtein(original, candidate) (primary)
        - Levenshtein(normalized(original), normalized(candidate)) * 0.7
        - Phonetic equality bonus
        """
        a = original_word.strip()
        b = candidate_word.strip()
        base = levenshtein(a.lower(), b.lower())
        n_orig = normalize(a)
        n_cand = normalize(b)
        norm_dist = levenshtein(n_orig, n_cand) if n_orig and n_cand else 999
        p_orig = phonetic_code(a)
        p_cand = phonetic_code(b)
        phon_bonus = 0 if p_orig == p_cand else 1
        # Weighted score
        score = base + 0.7 * norm_dist + 0.5 * phon_bonus
        # tie-breaker: absolute length difference
        score += 0.1 * abs(len(a) - len(b))
        return score

    def correct(self, word):
        # If exact match in reference (case-insensitive) return it immediately
        for w in self.reference:
            if w.lower() == word.strip().lower():
                return w

        cands = self.candidates(word)
        if not cands:
            # fallback: brute force search with small threshold over entire dictionary (rare)
            best = None
            best_score = float('inf')
            for cand in self.reference:
                sc = self.rank(word, cand)
                if sc < best_score:
                    best_score = sc
                    best = cand
            return best
        # rank candidates
        best = None
        best_score = float('inf')
        for cand in cands:
            sc = self.rank(word, cand)
            if sc < best_score:
                best_score = sc
                best = cand
        return best

# ----------------------------- Synthetic test --------------------------------

def make_error(word: str) -> str:
    """Apply a random single or double realistic error to a reference word.
    Types: delete, insert, substitute vowel, duplicate letter, transpose, vowel swap
    """
    w = word.strip()
    if not w:
        return w
    w = list(w)
    ops = ['delete', 'insert', 'substitute', 'duplicate', 'transpose', 'vowel_swap', 'case']
    op = random.choices(ops, [0.18,0.12,0.2,0.18,0.12,0.18,0.02])[0]
    vowels = 'aeiou'
    consonants = [c for c in 'abcdefghijklmnopqrstuvwxyz' if c not in vowels]
    if op == 'delete' and len(w) > 1:
        idx = random.randrange(len(w))
        del w[idx]
    elif op == 'insert':
        idx = random.randrange(len(w)+1)
        if random.random() < 0.6:
            ch = random.choice(vowels)
        else:
            ch = random.choice(consonants)
        w.insert(idx, ch)
    elif op == 'substitute':
        idx = random.randrange(len(w))
        # often vowel substitution
        if w[idx] in vowels and random.random() < 0.8:
            w[idx] = random.choice(vowels)
        else:
            w[idx] = random.choice(consonants + list(vowels))
    elif op == 'duplicate':
        idx = random.randrange(len(w))
        w.insert(idx, w[idx])
    elif op == 'transpose' and len(w) > 1:
        i = random.randrange(len(w)-1)
        w[i], w[i+1] = w[i+1], w[i]
    elif op == 'vowel_swap':
        # change vowel cluster: a <-> o, a <-> au, i <-> e, u <-> o
        for i,ch in enumerate(w):
            if ch in vowels:
                if ch == 'a':
                    w[i] = random.choice(['o','a'])
                elif ch == 'o':
                    w[i] = random.choice(['a','u'])
                elif ch == 'i':
                    w[i] = 'e'
                elif ch == 'e':
                    w[i] = 'i'
                elif ch == 'u':
                    w[i] = 'o'
                break
    elif op == 'case':
        # silly case changes
        s = ''.join(w)
        s = s.upper() if random.random()<0.5 else s.capitalize()
        return s
    return ''.join(w)


def synthetic_evaluate(reference_list, trials=10000):
    # Build corrector
    sc = SpellCorrector(reference_list)
    total = 0
    correct = 0
    misses = []
    start = time.time()
    for _ in range(trials):
        src = random.choice(reference_list)
        e = make_error(src)
        guess = sc.correct(e)
        total += 1
        if guess and guess.lower() == src.lower():
            correct += 1
        else:
            misses.append((e, src, guess))
    elapsed = time.time() - start
    accuracy = correct/total
    return accuracy, elapsed, misses[:20]

# -------------------------- File IO / CLI -----------------------------------

def process_files(reference_path, errors_path, output_path):
    with open(reference_path, 'r', encoding='utf-8') as f:
        reference = [line.strip() for line in f if line.strip()]
    with open(errors_path, 'r', encoding='utf-8') as f:
        errors = [line.strip() for line in f if line.strip()]

    corrector = SpellCorrector(reference)
    start = time.time()
    with open(output_path, 'w', encoding='utf-8') as out:
        out.write('File_Error Corrected\n')
        for e in errors:
            c = corrector.correct(e)
            out.write(f"{e} {c if c is not None else ''}\n")
    elapsed = time.time() - start
    print(f"Processed {len(errors)} lines in {elapsed:.2f}s. Output: {output_path}")


if __name__ == '__main__':
    if len(sys.argv) >= 4:
        reference_path = sys.argv[1]
        errors_path = sys.argv[2]
        output_path = sys.argv[3]
        process_files(reference_path, errors_path, output_path)
    else:
        print("No input files given — running synthetic test to demonstrate accuracy & efficiency.")
        # Create a synthetic reference dictionary of 5k or smaller depending on available words
        base_ref = [
            'Aam', 'Ram', 'Shyam', 'Pattaguyra', 'Bandegai', 'Sita', 'Gopal', 'Mohan', 'Ramesh', 'Aarti',
            'Bhanu', 'Devi', 'Kumar', 'Rani', 'Gayatri', 'Suresh', 'Manish', 'Rajesh', 'Vijay', 'Anil',
            'Priya', 'Pooja', 'Kajal', 'Sneha', 'Rohit', 'Asha', 'Kishore', 'Sumit', 'Nitin', 'Tina'
        ]
        # Expand by adding synthetic variants to reach ~5k
        ref = list(base_ref)
        while len(ref) < 5000:
            w = random.choice(base_ref)
            # create small variations to simulate realistic dictionary size
            if random.random() < 0.4:
                ref.append(w + random.choice(['', 'a', 'i', 'u']))
            else:
                ref.append(random.choice(base_ref))
        print(f"Reference size: {len(ref)} (synthetic)")

        acc, elapsed, sample_misses = synthetic_evaluate(ref, trials=10000)
        print(f"Synthetic test: accuracy={acc*100:.2f}%, time={elapsed:.2f}s over 10k queries")
        print("Sample misses (input, true, guessed):")
        for miss in sample_misses:
            print(miss)
        # Write a small sample output file
        with open('sample_output.txt', 'w', encoding='utf-8') as out:
            out.write('File_Error Corrected\n')
            sample_errors = [make_error(random.choice(ref)) for _ in range(50)]
            corrector = SpellCorrector(ref)
            for e in sample_errors:
                out.write(f"{e} {corrector.correct(e)}\n")
        print('Wrote sample_output.txt')
