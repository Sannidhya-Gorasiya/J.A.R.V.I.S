#!/usr/bin/python3
"""Atheris fuzz harness for core.viseme Unicode/text processing."""

import sys
import atheris

with atheris.instrument_imports():
    from core import viseme


def TestOneInput(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    text = fdp.ConsumeUnicodeNoSurrogates(fdp.ConsumeIntInRange(0, 512))

    # Exercise Unicode reduction, coverage calculation, and viseme tokenization.
    _ = viseme.coverage(text)
    visemes = viseme.text_to_visemes(text)

    # Exercise the streaming fusion path with synthetic audio frames.
    stream = viseme.VisemeStream()
    stream.feed_text(text)
    frame_count = fdp.ConsumeIntInRange(0, 16)
    audio = [
        (
            fdp.ConsumeFloatInRange(0.0, 1.0),
            fdp.ConsumeFloatInRange(0.0, 1.0),
            fdp.ConsumeFloatInRange(-1.0, 1.0),
        )
        for _ in range(frame_count)
    ]
    hop = fdp.ConsumeFloatInRange(0.001, 0.25)
    out = stream.frames(audio, hop)
    assert len(out) == len(audio)
    assert isinstance(visemes, list)


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
