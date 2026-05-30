#!/usr/bin/env python3
"""
Wordle ES - Analizador basado en Teoria de la Informacion
Calcula palabras optimas para Wordle en espanol usando entropia de Shannon.
"""

import math
import os
import sys
import time
import argparse
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set
from itertools import combinations

# Fuerza UTF-8 en Windows si es posible
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# ----------------------------------------------
# Constantes
# ----------------------------------------------
WORD_LEN  = 5
GREEN     = 'G'   # letra en posición correcta
YELLOW    = 'Y'   # letra en palabra pero posición incorrecta
GRAY      = '_'   # letra no en la palabra
PERFECT   = GREEN * WORD_LEN


# ----------------------------------------------
# Carga de palabras
# ----------------------------------------------
def load_words(filepath: str = None) -> List[str]:
    """Carga la lista de palabras desde archivo o la lista integrada."""
    default_path = os.path.join(os.path.dirname(__file__), "palabras_es.txt")
    path = filepath or default_path

    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = [line.strip().upper() for line in f if line.strip()]
    else:
        print(f"[!] No se encontró '{path}'. Usando lista vacía.")
        return []

    valid = []
    for w in raw:
        w = w.upper()
        if len(w) == WORD_LEN and all(c.isalpha() for c in w):
            valid.append(w)

    return list(dict.fromkeys(valid))   # deduplica preservando orden


# ----------------------------------------------
# Núcleo: cálculo de patrones
# ----------------------------------------------
def get_pattern(guess: str, answer: str) -> str:
    """
    Devuelve el patrón Wordle al adivinar 'guess' cuando la respuesta es 'answer'.
    Sigue las reglas oficiales de Wordle para letras repetidas.
    """
    pattern = [GRAY] * WORD_LEN
    pool    = Counter(answer)

    # Primera pasada: verdes
    for i in range(WORD_LEN):
        if guess[i] == answer[i]:
            pattern[i] = GREEN
            pool[guess[i]] -= 1

    # Segunda pasada: amarillos
    for i in range(WORD_LEN):
        if pattern[i] == GRAY and pool.get(guess[i], 0) > 0:
            pattern[i] = YELLOW
            pool[guess[i]] -= 1

    return "".join(pattern)


def pattern_distribution(guess: str, word_list: List[str]) -> Dict[str, int]:
    """Cuenta cuántas respuestas producen cada patrón para un intento dado."""
    dist: Dict[str, int] = defaultdict(int)
    for answer in word_list:
        dist[get_pattern(guess, answer)] += 1
    return dist


# ----------------------------------------------
# Entropía
# ----------------------------------------------
def entropy_of(counts: Dict[str, int]) -> float:
    """Entropía de Shannon en bits a partir de un diccionario de conteos."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def word_entropy(guess: str, word_list: List[str]) -> float:
    """Entropía esperada (bits) al usar 'guess' contra la lista de palabras posibles."""
    return entropy_of(pattern_distribution(guess, word_list))


def joint_entropy(guesses: List[str], word_list: List[str]) -> float:
    """
    Entropía conjunta de un conjunto de intentos.
    Cada respuesta posible genera una tupla de patrones; calculamos la entropía
    de esa distribución.
    """
    n = len(word_list)
    if n == 0:
        return 0.0
    dist: Dict[tuple, int] = defaultdict(int)
    for answer in word_list:
        key = tuple(get_pattern(g, answer) for g in guesses)
        dist[key] += 1
    h = 0.0
    for c in dist.values():
        p = c / n
        h -= p * math.log2(p)
    return h


# ----------------------------------------------
# Filtrado de palabras
# ----------------------------------------------
def filter_by_pattern(word_list: List[str], guess: str, pattern: str) -> List[str]:
    """Devuelve las palabras de la lista coherentes con el resultado del intento."""
    return [w for w in word_list if get_pattern(guess, w) == pattern]


def apply_constraints(word_list: List[str],
                      banned:    Set[str]        = frozenset(),
                      required:  Set[str]        = frozenset(),
                      greens:    Dict[int, str]  = None,
                      yellows:   Dict[int, Set[str]] = None) -> List[str]:
    """
    Filtra la lista por restricciones manuales:
      banned   – letras que no pueden aparecer
      required – letras que deben aparecer
      greens   – {posición: letra} confirmadas
      yellows  – {posición: {letras}} que están en la palabra pero no en esa posición
    """
    greens  = greens  or {}
    yellows = yellows or {}
    out = []
    for word in word_list:
        if any(c in banned for c in word):
            continue
        if not all(c in word for c in required):
            continue
        if any(word[i] != c for i, c in greens.items()):
            continue
        skip = False
        for pos, letters in yellows.items():
            for c in letters:
                if word[pos] == c:
                    skip = True
                    break
            if skip:
                break
        if not skip:
            out.append(word)
    return out


# ----------------------------------------------
# Ranking de palabras
# ----------------------------------------------
def rank_words(candidates: List[str],
               word_list:  List[str],
               top_n:      int  = 20,
               verbose:    bool = True) -> List[Tuple[str, float]]:
    """Ordena los candidatos por entropía descendente."""
    results = []
    total   = len(candidates)
    for i, word in enumerate(candidates):
        if verbose and (i % 50 == 0 or i == total - 1):
            print(f"\r  Evaluando... {i+1}/{total}", end="", flush=True)
        results.append((word, word_entropy(word, word_list)))
    if verbose:
        print()
    results.sort(key=lambda x: -x[1])
    return results[:top_n] if top_n > 0 else results


# ----------------------------------------------
# Conjuntos iniciales de N palabras
# ----------------------------------------------
def best_starting_set_greedy(word_list:  List[str],
                              n:          int = 2,
                              candidates: List[str] = None,
                              verbose:    bool = True) -> Tuple[List[str], float]:
    """
    Algoritmo greedy: en cada paso elige la palabra que maximiza la entropía
    conjunta con las ya elegidas.
    """
    if candidates is None:
        candidates = word_list
    chosen = []
    for step in range(n):
        if verbose:
            print(f"\n  Paso {step+1}/{n}: evaluando {len(candidates)} candidatos...")
        best_word, best_h = None, -1.0
        total = len(candidates)
        for i, word in enumerate(candidates):
            if word in chosen:
                continue
            if verbose and i % 50 == 0:
                print(f"\r    {i}/{total}", end="", flush=True)
            h = joint_entropy(chosen + [word], word_list)
            if h > best_h:
                best_h, best_word = h, word
        chosen.append(best_word)
        if verbose:
            print(f"\r    Mejor: {best_word}  (H={best_h:.4f} bits)          ")
    return chosen, joint_entropy(chosen, word_list)


def best_starting_set_exhaustive(word_list:  List[str],
                                  n:          int = 2,
                                  candidates: List[str] = None,
                                  top_k:      int = 5,
                                  verbose:    bool = True) -> List[Tuple[List[str], float]]:
    """
    Búsqueda exhaustiva (solo práctica para n=2 con listas pequeñas).
    Devuelve los top_k mejores conjuntos.
    """
    if candidates is None:
        candidates = word_list
    total_pairs = len(candidates) * (len(candidates) - 1) // 2
    if verbose:
        print(f"  Evaluando {total_pairs:,} combinaciones...")
    results = []
    for i, combo in enumerate(combinations(candidates, n)):
        if verbose and i % 500 == 0:
            print(f"\r  {i:,}/{total_pairs:,}", end="", flush=True)
        h = joint_entropy(list(combo), word_list)
        results.append((list(combo), h))
    if verbose:
        print()
    results.sort(key=lambda x: -x[1])
    return results[:top_k]


# ----------------------------------------------
# Análisis de patrones dados
# ----------------------------------------------
def analyze_guesses(guesses_patterns: List[Tuple[str, str]],
                    word_list: List[str],
                    verbose: bool = True) -> List[str]:
    """
    Dado 1 o 2 intentos con sus patrones, filtra las palabras posibles y
    muestra estadísticas.
    Retorna la lista de palabras restantes.
    """
    remaining = word_list[:]
    if verbose:
        print("\n" + "=" * 55)
        print("  Análisis de patrones")
        print("=" * 55)

    for guess, pattern in guesses_patterns:
        before = len(remaining)
        remaining = filter_by_pattern(remaining, guess, pattern)
        after  = len(remaining)
        if verbose:
            print(f"\n  Intento : {guess}")
            print(f"  Patrón  : {_pretty_pattern(pattern)}")
            print(f"  Palabras eliminadas: {before - after}  ({before} → {after})")
            for i, (letter, color) in enumerate(zip(guess, pattern)):
                if color == GREEN:
                    print(f"    pos {i+1}: '{letter}' * verde  – está aquí")
                elif color == YELLOW:
                    print(f"    pos {i+1}: '{letter}' ~ amarillo – en la palabra, no aquí")
                else:
                    print(f"    pos {i+1}: '{letter}' ✗ gris  – no está")

    if verbose:
        print(f"\n  --------------------------------------")
        print(f"  Palabras posibles restantes: {len(remaining)}")
        if remaining:
            display = sorted(remaining)
            if len(display) <= 30:
                print(f"  {', '.join(display)}")
            else:
                print(f"  {', '.join(display[:30])}  ... (+{len(display)-30} más)")

        if 1 < len(remaining) <= 500:
            print("\n  Mejores próximos intentos (por entropía):")
            ranked = rank_words(remaining, remaining, top_n=5, verbose=False)
            for word, h in ranked:
                print(f"    {word}  {h:.4f} bits")

    return remaining


def _pretty_pattern(pattern: str) -> str:
    icons = {GREEN: "[G]", YELLOW: "[Y]", GRAY: "[_]"}
    return " ".join(icons.get(c, c) for c in pattern)


# ----------------------------------------------
# Modo interactivo (solucionador)
# ----------------------------------------------
def interactive_solver(word_list: List[str]) -> None:
    remaining = word_list[:]
    print("\n" + "=" * 55)
    print("  Solucionador interactivo")
    print("=" * 55)
    print("  Patrón: G=verde  Y=amarillo  _=gris")
    print("  Ejemplo: ARENA G_Y_G")
    print("  Escribe 'salir' para terminar.\n")

    while True:
        n = len(remaining)
        print(f"\n  Palabras posibles: {n}")
        if n == 0:
            print("  ¡Sin candidatas! Revisa los patrones.")
            break
        if n == 1:
            print(f"  * La palabra es: {remaining[0]}")
            break
        if n <= 15:
            print(f"  Candidatas: {', '.join(sorted(remaining))}")

        ranked = rank_words(remaining, remaining, top_n=5, verbose=False)
        print("  Mejor(es) siguiente(s):")
        for w, h in ranked:
            print(f"    {w}  ({h:.4f} bits)")

        line = input("\n  PALABRA PATRON > ").strip().upper()
        if line in ("SALIR", "Q", "QUIT", "EXIT"):
            break

        parts = line.split()
        if len(parts) != 2:
            print("  Formato: PALABRA PATRON  (ej. ARENA G_Y_G)")
            continue

        guess, pattern = parts
        if len(guess) != WORD_LEN:
            print(f"  La palabra debe tener {WORD_LEN} letras.")
            continue
        if len(pattern) != WORD_LEN or not all(c in "GY_" for c in pattern):
            print("  El patrón debe tener 5 caracteres: G, Y o _")
            continue

        remaining = filter_by_pattern(remaining, guess, pattern)


# ----------------------------------------------
# CLI
# ----------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wordle_es",
        description="Analizador de Wordle en Español – Teoría de la Información",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python wordle_es.py --mejor
  python wordle_es.py --mejor --top 20
  python wordle_es.py --conjunto 2
  python wordle_es.py --conjunto 3
  python wordle_es.py --conjunto 2 --exhaustivo
  python wordle_es.py --mejor --prohibidas AEO
  python wordle_es.py --analizar "ARENA G_Y_G"
  python wordle_es.py --analizar "ARENA G_Y_G" "CLARO _GG__"
  python wordle_es.py --interactivo
  python wordle_es.py --palabras mi_lista.txt --mejor
        """,
    )
    p.add_argument("--palabras",    type=str,  default=None,  help="Archivo con palabras (una por línea)")
    p.add_argument("--mejor",       action="store_true",      help="Calcular la mejor palabra inicial")
    p.add_argument("--top",         type=int,  default=10,    help="Cuántas palabras mostrar (default 10)")
    p.add_argument("--conjunto",    type=int,  default=None,  metavar="N", help="Mejor conjunto de N palabras")
    p.add_argument("--exhaustivo",  action="store_true",      help="Búsqueda exhaustiva para --conjunto 2")
    p.add_argument("--prohibidas",  type=str,  default="",    help="Letras prohibidas, ej: AEO")
    p.add_argument("--requeridas",  type=str,  default="",    help="Letras requeridas, ej: AE")
    p.add_argument("--analizar",    type=str,  nargs="+",     metavar="INTENTO",
                   help='Analizar 1 o 2 intentos: "ARENA G_Y_G" ["CLARO _GG__"]')
    p.add_argument("--interactivo", action="store_true",      help="Modo solucionador paso a paso")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    print("=" * 55)
    print("  Wordle ES  -  Teoría de la Información")
    print("=" * 55)

    words = load_words(args.palabras)
    print(f"  Palabras cargadas: {len(words)}")

    # Restricciones globales
    banned   = set(args.prohibidas.upper())
    required = set(args.requeridas.upper())
    if banned or required:
        words = apply_constraints(words, banned=banned, required=required)
        print(f"  Palabras tras restricciones: {len(words)}")

    if not words:
        print("  [!] Lista vacía. Revisa el archivo o las restricciones.")
        return

    # -- modo interactivo ----------------------
    if args.interactivo:
        interactive_solver(words)
        return

    # -- análisis de patrones ------------------
    if args.analizar:
        pairs = []
        for item in args.analizar:
            parts = item.strip().upper().split()
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
            else:
                print(f"  [!] Formato incorrecto: '{item}'  →  usa \"PALABRA PATRON\"")
        if pairs:
            analyze_guesses(pairs, words)
        return

    # -- mejor conjunto de N palabras ---------
    if args.conjunto:
        n = args.conjunto
        t0 = time.time()
        if args.exhaustivo and n == 2:
            print(f"\n  Búsqueda exhaustiva de conjuntos de {n} palabras...")
            results = best_starting_set_exhaustive(words, n=n, top_k=args.top)
            dt = time.time() - t0
            print(f"\n  Top {len(results)} conjuntos de {n} palabras  ({dt:.1f}s)")
            print("  " + "-" * 50)
            for rank, (ws, h) in enumerate(results, 1):
                unique = sorted(set("".join(ws)))
                print(f"  {rank:>2}. {' + '.join(ws)}")
                print(f"      Entropía conjunta: {h:.4f} bits")
                print(f"      Letras únicas: {len(unique)}  ({' '.join(unique)})")
        else:
            print(f"\n  Búsqueda greedy de conjunto de {n} palabras...")
            chosen, h = best_starting_set_greedy(words, n=n)
            dt = time.time() - t0
            unique = sorted(set("".join(chosen)))
            print(f"\n  == Mejor conjunto de {n} palabras  ({dt:.1f}s) ==")
            print(f"  Palabras      : {' + '.join(chosen)}")
            print(f"  Entropía total: {h:.4f} bits")
            print(f"  Letras únicas : {len(unique)}  ({' '.join(unique)})")

            # Entropía individual de cada palabra también
            print("\n  Entropía individual de cada palabra en el conjunto:")
            for w in chosen:
                he = word_entropy(w, words)
                print(f"    {w}  {he:.4f} bits")
        return

    # -- mejor palabra inicial (default) ------
    if args.mejor or True:
        print(f"\n  Calculando top {args.top} palabras iniciales...")
        t0 = time.time()
        ranked = rank_words(words, words, top_n=args.top, verbose=True)
        dt = time.time() - t0

        max_h = math.log2(len(words))
        print(f"\n  Top {len(ranked)} palabras iniciales  ({dt:.1f}s)")
        print(f"  (Entropía máxima teórica: {max_h:.4f} bits para {len(words)} palabras)")
        print("  " + "-" * 55)
        print(f"  {'#':>3}  {'Palabra':<8}  {'Entropía':>10}  {'Patrones':>9}  {'Max bucket':>10}")
        print("  " + "-" * 55)

        for i, (word, h) in enumerate(ranked, 1):
            dist     = pattern_distribution(word, words)
            n_pats   = len(dist)
            max_buck = max(dist.values())
            bar      = "█" * int(h / max_h * 20) if max_h > 0 else ""
            print(f"  {i:>3}  {word:<8}  {h:>10.4f}  {n_pats:>9}  {max_buck:>10}  {bar}")

        best_word, best_h = ranked[0]
        print(f"\n  * Mejor palabra inicial: {best_word}  ({best_h:.4f} bits)")


if __name__ == "__main__":
    main()
