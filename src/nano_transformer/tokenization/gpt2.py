from functools import lru_cache


@lru_cache
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """
    Returns a printable Unicode surrogate for each byte value used by GPT-2's tokenizer files.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))
