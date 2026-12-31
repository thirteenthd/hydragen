#!/usr/bin/env python3
"""Offline contract tests for HydraGen Stage M19-X lane L5: a turn the server cut off inside a tool call.

A generation can end for reasons that are not the model's own stop: max_tokens reached, the client hung up, the
engine failed, the connection dropped, a timeout.  ``serve/server.py`` passes exactly those to
``OutputParser.finish()`` - "length", "cancel", "error", "disconnect", "timeout" - and at that moment the parser was
still holding an unfinished call back and flushed what it held verbatim, so the message content was unbalanced
markup a client is supposed to read as the reply.

Every test here is in-process, against ``OutputParser``: it pins the parser layer, where the flush happens.  The
serve layer is a separate gate (section 7 of the report): on the live v0.4.5 serve the markup reached
``message.content`` at ``tool_choice=auto`` (``max_tokens=6`` gave ``<tool_call>\\n<function=get_weather``, and
``max_tokens=24`` gave a whole terminated block, 5 markup hits, ``finish_reason=length``, no ``tool_calls``), while
at ``tool_choice=required`` a truncated turn already returned empty content and no ``tool_calls``.
``ProbeRowsAtTheParserLayer`` feeds exactly the text those rows produced; it does not stand in for the HTTP gate.

The fix does this, and only this:

  * only a turn the server cut short loses call markup.  A turn that ended on its own (``finish()`` with no reason,
    or "stop") is the model's own output and keeps every byte it wrote - the same rule the reasoning stream already
    uses for a call it held to the end of the turn (#1058, #530);
  * only a block that opens and never closes is dropped.  A whole call, prose before a call, a call the model quoted
    and then talked about, and the reasoning stream are untouched, in every dialect the parser reads a call in: the
    wrapper and ``<function=NAME>`` (#210), ``<parameter=NAME>`` as the opener and the JSON form inside the wrapper
    (#2037), the misspelt ``<toolcall>`` opener (#5276), the prefixed ``<function=tools NAME>`` name (#5409) and the
    drifted ``<=NAME>`` / ``<function:NAME>`` / ``<NAME>`` openers (#3441);
  * nothing is stripped while the turn is still running, and no new call grammar is read: a cut turn keeps the prose
    the model got out, or an empty message when it wrote nothing but the call it was cut inside.

The finish reason is not touched: such a turn still reports "length".

Pure ASCII, unittest-only, zero GPU/build/network dependencies.

    python -m unittest serve.test_v046_toolcall_truncation_leak -v
"""
from __future__ import annotations

import collections
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, cut_call_markup  # noqa: E402

TOOLS = [{"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}},
         {"name": "write", "parameters": {"properties": {"path": {"type": "string"},
                                                          "content": {"type": "string"}}}},
         {"name": "actio", "parameters": {"properties": {"command": {"type": "string"}}}}]

# The tools the live probe declared, so the rows it produced can be fed through this suite unchanged.
WEATHER_TOOLS = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]

REST = "<parameter=path>\na.py\n</parameter>\n</function>"
READ = "<function=read>\n" + REST
WRITE = "<function=write>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>"
ACTIO = "<function=tools actio>\n<parameter=command>\nls\n</parameter>\n</function>"
BARE_TOOLS = "<function=tools>\n<parameter=path>\n/x\n</parameter>\n</function>"
PARAMS = "<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>"
JSON_WRITE = '{"name": "write", "arguments": {"path": "b.md", "content": "hi"}}'
PROSE = "Let me look.\n\n"
CALLED = "Let me look."        # what the parser had already flushed when the call block began

READ_CALL = [["read", {"path": "a.py"}]]
WRITE_CALL = [["write", {"path": "b.py", "content": "hi"}]]
JSON_CALL = [["write", {"path": "b.md", "content": "hi"}]]
ACTIO_CALL = [["actio", {"command": "ls"}]]

# A turn the server cut short, and the model's own end of turn.  The two groups must never be confused.
CUT_REASONS = ("length", "cancel", "error", "disconnect", "timeout")
NATURAL_REASONS = (None, "stop")
ALL_REASONS = NATURAL_REASONS + CUT_REASONS
ALL_FLAGS = ((False, False), (False, True), (True, False), (True, True))    # stream_tools x tool_call_recovery
RECOVERY_ON = ((False, True), (True, True))
RECOVERY_OFF = ((False, False), (True, False))
STREAM_OFF = ((False, False), (False, True))                                 # the arguments are not streamed
STEPS = (1, 3, 4, 7, 4096)                                                  # feed chunk sizes, as a stream arrives

# One call to a declared tool, written in every dialect the parser reads a call in.
BLOCKS = {
    "wrapper": "<tool_call>\n" + READ + "\n</tool_call>",
    "wrapper-no-function-close": "<tool_call>\n<function=read>\n" + REST + "\n</tool_call>",
    "wrapper-no-wrapper-close": "<tool_call>\n" + READ,
    "misspelt-toolcall": "<toolcall>\n" + READ + "\n</tool_call>",
    "misspelt-tool-call": "<tool-call>\n" + READ + "\n</tool_call>",
    "parameter-as-opener": "<tool_call>\n<parameter=write>\n" + PARAMS + "\n</tool_call>",
    "json-in-wrapper": "<tool_call>\n" + JSON_WRITE + "\n</tool_call>",
    "json-in-wrapper-no-closer": "<tool_call>\n" + JSON_WRITE,
    "bare-function": WRITE,
    "prefixed-space": "<tool_call>\n" + ACTIO + "\n</tool_call>",
    "prefixed-bare": "<tool_call>\n" + BARE_TOOLS + "\n</tool_call>",
    "loose-equals": "<=read>\n" + REST,
    "loose-colon": "<function:read>\n" + REST,
    "loose-name": "<read>\n" + REST,
    "loose-equals-in-wrapper": "<tool_call>\n<=read>\n" + REST,
    "loose-colon-in-wrapper": "<tool_call>\n<function:read>\n" + REST,
    "loose-name-in-wrapper": "<tool_call>\n<read>\n" + REST,
}

# The dialects whose block the parser holds back as a call from its opening tag on, whatever else is set.
HELD = ("wrapper", "wrapper-no-function-close", "wrapper-no-wrapper-close", "misspelt-toolcall",
        "misspelt-tool-call", "prefixed-space", "loose-equals-in-wrapper", "loose-colon-in-wrapper",
        "loose-name-in-wrapper")

# The dialects whose complete block the parser leaves alone at every setting: the block closes, or the opener is one
# it never holds back.  These are the "nothing else moved" half of the contract.
UNCUT = tuple(n for n in BLOCKS if BLOCKS[n] != "<tool_call>\n" + READ
              and n not in ("json-in-wrapper-no-closer", "loose-equals-in-wrapper",
                            "loose-colon-in-wrapper", "loose-name-in-wrapper"))

Turn = collections.namedtuple("Turn", "calls content reasoning args unread notes")


def turn(text, reason, thinking=False, stream_tools=False, recover=False, step=4096, tools=None):
    """What a client gets when a turn that produced `text` ends for `reason`, fed in `step`-sized deltas."""
    p = OutputParser(thinking=thinking, tools=tools or TOOLS, stream_tools=stream_tools, recover=recover)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish(reason)

    def said(kind):
        return "".join(e.text or "" for e in evs if e.kind == kind)

    return Turn([[e.call.name, e.call.arguments] for e in evs if e.kind == "tool_call"], said("content"),
                said("reasoning"), said("tool_args"), p.unread, len(p.notes))


def shape(t):
    """A Turn as a comparable value: the lists inside it are what make a Turn unhashable."""
    return (t.content, t.reasoning, t.args, t.unread, t.notes, json.dumps(t.calls))


def cut_shapes(block):
    """The text of a turn cut inside `block`, by where it was cut: inside the opening tag, inside a function name,
    inside a ``<parameter=`` opener, inside a parameter's value, or inside a closing tag.  Every shape is a prefix of
    the block, which is what a cut-off generation leaves behind."""
    at = {"mid-tag": block.find("<") + 4}
    i = block.find("<function=")
    if i >= 0:
        at["mid-function-name"] = i + len("<function=") + 2
    i = block.find("<parameter=")
    if i >= 0:
        at["mid-parameter"] = i + 6
    i = block.find("<parameter=path>")
    if i >= 0:
        at["mid-value"] = i + len("<parameter=path>") + 1
    i = block.rfind("</tool_call>")
    if i >= 0:
        at["mid-closer"] = i + 6
        at["mid-closer-late"] = i + len("</tool_call>") - 1
    return {name: block[:n] for name, n in sorted(at.items()) if 0 < n < len(block)}


def matrix():
    """Every dialect, every shape of it, every setting, every feed chunk size."""
    for name, block in BLOCKS.items():
        shapes = dict(cut_shapes(block))
        shapes["complete"] = block
        shapes["prose-then-call"] = PROSE + block
        shapes["call-then-prose"] = block + "\nDone."
        for shape_name, text in shapes.items():
            for stream_tools, recover in ALL_FLAGS:
                for step in (1, 7, 4096):
                    yield name, shape_name, text, stream_tools, recover, step


class ServeCase(unittest.TestCase):
    """Shared checks.  One expected answer, every setting, every feed chunk size, every way the turn ends."""

    def check(self, text, want_content, want_calls=(), reasons=CUT_REASONS, flags=ALL_FLAGS, steps=STEPS,
              thinking=False, tools=None):
        for stream_tools, recover in flags:
            for reason in reasons:
                for step in steps:
                    with self.subTest(text=text, reason=reason, stream_tools=stream_tools, recover=recover,
                                      step=step):
                        got = turn(text, reason, thinking=thinking, stream_tools=stream_tools, recover=recover,
                                   step=step, tools=tools)
                        self.assertEqual(got.content, want_content)
                        self.assertEqual(got.calls, [list(c) for c in want_calls])

    def kept_as_is(self, text, flags=ALL_FLAGS, steps=STEPS, thinking=False, tools=None):
        """The answer is what the parser was given, for every reason a turn ends for."""
        self.check(text, text, (), ALL_REASONS, flags, steps, thinking, tools)

    def untouched(self, text, flags=ALL_FLAGS, steps=STEPS, thinking=False, tools=None):
        """Cut short or not, the answer text, the reasoning, the argument stream and the parser's own state are the
        same as they are at a natural stop, so the strip reaches nothing it should not."""
        for stream_tools, recover in flags:
            for step in steps:
                for reason in ALL_REASONS:
                    with self.subTest(text=text, reason=reason, stream_tools=stream_tools, recover=recover,
                                      step=step):
                        got = turn(text, reason, thinking=thinking, stream_tools=stream_tools, recover=recover,
                                   step=step, tools=tools)
                        want = turn(text, "stop", thinking=thinking, stream_tools=stream_tools, recover=recover,
                                    step=step, tools=tools)
                        self.assertEqual((got.content, got.reasoning, got.args, got.unread, got.notes),
                                         (want.content, want.reasoning, want.args, want.unread, want.notes),
                                         (reason, got, want))


class CutTurnKeepsNoCallMarkup(ServeCase):
    """The leak itself."""

    # The openers the parser holds back as a call at every setting, cut off inside.
    HELD_OPENER = ("<tool_call>\n<function=", "<tool_call>\n<function=rea", "<tool_call>\n<function=re", "<tool_call>",
                   "<tool", "<tool_call>\n<function=tool", "<tool_call><function=", "<")
    # What a model wrote in a turn the server cut at max_tokens=6, on the live serve, before this fix.
    LIVE_OPENER = "<tool_call>\n<function=get_weather"

    def test_the_partial_opener_of_a_cut_turn_is_not_the_answer(self):
        # The in-process shape of the probe row `auto` at `max_tokens=6`: the model wrote the opener and the turn was
        # cut inside it, and every byte of that opener was still held back when the turn ended.
        for text in self.HELD_OPENER:
            self.check(text, "")
        self.check(self.LIVE_OPENER, "", (), CUT_REASONS, ALL_FLAGS, STEPS, False, WEATHER_TOOLS)
        # Not every opener is held back at every setting, and these are pinned where the parser actually holds them:
        # ``<function=``, ``<function=wr`` and ``<tool_call>\n<param`` only when tool_call_recovery is on, in
        # MarkupTheParserStreamedAsTextStaysText; ``<parameter=path>`` names no tool and is answer text there too.

    def test_a_cut_inside_a_tag_a_name_or_a_parameter_is_not_the_answer(self):
        for name in HELD:
            for where, text in cut_shapes(BLOCKS[name]).items():
                with self.subTest(dialect=name, cut_at=where, text=text):
                    self.check(text, "")

    def test_a_cut_inside_a_closing_tag_is_not_the_answer(self):
        # The call itself is whole here; only its closer was cut off.  The wrapper opened and never closed, so the
        # block is call markup to the end of the turn and the answer keeps nothing of it.
        for text in ("<tool_call>\n" + READ + "\n</tool", "<tool_call>\n" + READ + "\n</tool_cal",
                     "<tool_call>\n" + READ + "\n</tool_call", "<tool_call>\n" + READ + "\n</fun",
                     "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</tool",
                     "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</tool_call",
                     "<tool_call>\n" + ACTIO + "\n</tool", "<toolcall>\n" + READ + "\n</tool",
                     "<tool-call>\n" + READ + "\n</tool"):
            self.check(text, "")
        # The JSON form inside a wrapper cut inside its closer is held back only when tool_call_recovery is on, and
        # ``<=read> ... </para`` is a drifted opener no setting reads as a call: both are pinned in
        # MarkupTheParserStreamedAsTextStaysText.

    def test_a_whole_call_whose_wrapper_never_closed_is_not_the_answer(self):
        # A whole call, written inside a wrapper that the turn never got to close: it is still markup that opened
        # and never closed, so a cut turn does not answer with it.
        for text in ("<tool_call>\n" + READ, BLOCKS["wrapper-no-wrapper-close"],
                     "<tool_call>\n" + READ + "\n</function>"):
            self.check(text, "", (), CUT_REASONS, ALL_FLAGS, STEPS)
        # The same shape in the JSON form is only held back by tool_call_recovery: with it on the cut turn loses the
        # call, with it off the parser streamed it as answer text and there is nothing held to strip.
        for text in ("<tool_call>\n" + JSON_WRITE, BLOCKS["json-in-wrapper-no-closer"]):
            self.check(text, "", (), CUT_REASONS, RECOVERY_ON)
            self.check(text, text, (), NATURAL_REASONS)

    def test_every_way_a_turn_is_cut_short_answers_the_same_way(self):
        for name, where, text in [(n, w, t) for n in BLOCKS for w, t in
                                  list(cut_shapes(BLOCKS[n]).items()) + [("complete", BLOCKS[n])]]:
            for stream_tools, recover in ALL_FLAGS:
                with self.subTest(dialect=name, cut_at=where, stream_tools=stream_tools, recover=recover):
                    by_reason = {r: shape(turn(text, r, stream_tools=stream_tools, recover=recover))
                                 for r in CUT_REASONS}
                    self.assertEqual(len(set(by_reason.values())), 1, by_reason)

    def test_a_turn_that_ended_on_its_own_keeps_every_byte_it_wrote(self):
        for name, where, text in [(n, w, t) for n in BLOCKS for w, t in
                                  list(cut_shapes(BLOCKS[n]).items()) + [("complete", BLOCKS[n])]]:
            for stream_tools, recover in ALL_FLAGS:
                with self.subTest(dialect=name, cut_at=where, stream_tools=stream_tools, recover=recover):
                    a = turn(text, None, stream_tools=stream_tools, recover=recover)
                    b = turn(text, "stop", stream_tools=stream_tools, recover=recover)
                    self.assertEqual(shape(a), shape(b))
        # And the text the fix strips at a cut turn is still the answer when the model stopped by itself.
        for text in ("<tool_call>\n<function=", "<tool_call>", "<tool", "<tool_call>\n" + READ + "\n</tool_cal",
                     "<tool_call>\n" + JSON_WRITE, "<=read>\n<parameter=path>\na.py\n</para", "<fun",
                     "<function=wr", "<"):
            self.check(text, text, (), NATURAL_REASONS)
        # A whole call in a wrapper the model never closed is answer text at a natural stop only where the parser
        # does not read it as a call, which is where the arguments are not streamed (see ACompleteCallInTheCut).
        self.check("<tool_call>\n" + READ, "<tool_call>\n" + READ, (), NATURAL_REASONS, STREAM_OFF)


class CutTurnKeepsItsProse(ServeCase):
    """What the model did get out stays in the answer, exactly as it was flushed."""

    def test_prose_written_before_the_cut_call_survives(self):
        for name in HELD:
            for where, text in cut_shapes(BLOCKS[name]).items():
                want = PROSE if where in ("mid-tag", "mid-function-name") else CALLED
                with self.subTest(dialect=name, cut_at=where, text=PROSE + text):
                    self.check(PROSE + text, want)

    def test_prose_written_before_a_cut_call_survives_in_every_block_the_strip_reaches(self):
        for text in ("<tool_call>\n" + READ, "<tool_call>\n" + READ + "\n</function>",
                     "<tool_call>\n<=read>\n" + REST, "<tool_call>\n<function:read>\n" + REST,
                     "<tool_call>\n<read>\n" + REST):
            self.check(PROSE + text, CALLED)
        # The JSON form inside a wrapper that never closed is only held back when tool_call_recovery is on.  With it
        # on the answer keeps its prose; with it off the parser streamed the call as answer text while the turn ran,
        # so nothing is held when the turn ends and the answer is the whole of it.
        for text in ("<tool_call>\n" + JSON_WRITE, BLOCKS["json-in-wrapper-no-closer"]):
            self.check(PROSE + text, CALLED, (), CUT_REASONS, RECOVERY_ON)
            self.untouched(PROSE + text, RECOVERY_OFF)

    def test_markup_the_model_went_on_talking_about_is_untouched(self):
        # A block that does not run to the end of the turn is the model talking, not a call it was writing.
        for text in ("<tool_call>\n" + READ + "\nDone.",                      # unclosed wrapper, then prose
                     "<tool_call>\n" + READ + "\nwhich is how I wrote it.",
                     "<toolcall>\n" + READ + "\nDone.", "<tool-call>\n" + READ + "\nDone.",
                     "<tool_call>\n<=read>\n<parameter=path>\na.py\n</parameter>\nDone.",
                     "<=read>\n<parameter=path>\na.py\n</parameter>\nDone.",
                     "<=read>\n<parameter=path>\na.py\n</parameter>\n</function>\nDone.",
                     "<=read>\n<parameter=path>\na.py\n</para\nDone.",
                     "<tool_call>\n<parameter=path>\na.py\nDone.",
                     "See <https://example.com/a?b=c",
                     "The marker <tool_call> is what the model writes.",
                     "a < b and c > d"):
            self.untouched(text)
        for name in UNCUT:
            self.untouched(PROSE + BLOCKS[name])
            self.untouched(BLOCKS[name] + "\nDone.")
        for name in ("wrapper-no-wrapper-close", "json-in-wrapper-no-closer", "loose-equals-in-wrapper",
                     "loose-colon-in-wrapper", "loose-name-in-wrapper"):
            self.untouched(BLOCKS[name] + "\nDone.")       # closed off by the prose that followed

    def test_a_url_and_plain_angle_brackets_are_not_call_markup(self):
        # A `<` counts as markup only when it opens the tail the parser is still holding.  Prose that happens to hold
        # a comparison or a URL keeps it, at every reason a turn ends for.  A lone `<` is a held opener at a cut turn
        # and is pinned in CutTurnKeepsNoCallMarkup.
        for text in ("See <https://example.com/a?b=c", "a < b and c > d", "x <= y", "<|", "Let me look."):
            self.kept_as_is(text)


class WholeAndRecoveredCallsAreUntouched(ServeCase):
    """A call the parser completes answers exactly as it did before the fix, in every dialect."""

    def test_a_complete_call_is_still_a_call(self):
        for name, want in (("wrapper", READ_CALL), ("wrapper-no-function-close", READ_CALL),
                           ("misspelt-toolcall", READ_CALL), ("misspelt-tool-call", READ_CALL),
                           ("prefixed-space", ACTIO_CALL)):
            for stream_tools, recover in ALL_FLAGS:
                self.check(BLOCKS[name], "", want, ALL_REASONS, ((stream_tools, recover),))
        # These three are read as a call only when tool_call_recovery is on (#2037, #3441).
        for name, want in (("parameter-as-opener", WRITE_CALL), ("json-in-wrapper", JSON_CALL),
                           ("bare-function", WRITE_CALL)):
            for stream_tools, recover in RECOVERY_ON:
                self.check(BLOCKS[name], "", want, ALL_REASONS, ((stream_tools, recover),))

    def test_a_complete_call_keeps_its_prose_and_its_call(self):
        self.check(PROSE + BLOCKS["wrapper"], CALLED, READ_CALL, ALL_REASONS)
        self.check(BLOCKS["wrapper"] + "\nDone.", "Done.", READ_CALL, ALL_REASONS)
        self.check(PROSE + BLOCKS["wrapper-no-function-close"], CALLED, READ_CALL, ALL_REASONS)
        self.check(BLOCKS["wrapper-no-function-close"] + "\nDone.", "Done.", READ_CALL, ALL_REASONS)
        self.check(PROSE + BLOCKS["prefixed-space"], CALLED, ACTIO_CALL, ALL_REASONS)
        self.check(BLOCKS["prefixed-space"] + "\nDone.", "Done.", ACTIO_CALL, ALL_REASONS)
        self.check(PROSE + BLOCKS["misspelt-toolcall"], CALLED, READ_CALL, ALL_REASONS)
        # The whole call inside a wrapper the model never closed is not kept as a call: see ACompleteCallInTheCut.

    def test_the_dialects_the_parser_never_read_as_a_call_keep_their_text(self):
        # No wrapper to hold back: a name-less ``<function=tools>`` opener and the drifted openers stay answer text
        # at every setting and for every way the turn ends - before the fix and after it.
        for name in ("prefixed-bare", "loose-equals", "loose-colon", "loose-name"):
            self.kept_as_is(BLOCKS[name])
        for name in ("parameter-as-opener", "json-in-wrapper", "bare-function"):
            self.kept_as_is(BLOCKS[name], RECOVERY_OFF)


class MarkupTheParserStreamedAsTextStaysText(ServeCase):
    """Where the strip does not reach, and why.  Pinned so a later change is a decision, not an accident.

    With ``tool_call_recovery`` off, a call written without the wrapper - a bare ``<function=NAME>`` block, a drifted
    ``<=NAME>`` / ``<NAME>`` / ``<function:NAME>`` opener, a ``<parameter=NAME>`` opener, the JSON form - is not held
    back as a call while the turn runs: the parser streams it as answer text.  Nothing is held when the turn ends, so
    there is nothing to strip and the markup stays answer text.  Turn recovery on and the block is held back, and a cut
    turn loses it like any other.  That is the leftover this lane does not close; it changes no streaming behaviour.
    """

    HELD_ONLY_WHEN_RECOVERING = (
        "<fun", "<function=", "<function=wr", "<function=write>\n<param",
        "<function=write>\n<parameter=path>\n", "<function=read>\n</param",
        "<function=read>\n<parameter=path>\na.py\n</parameter>",
        "<function=read>\n<parameter=path>\na.py\n</parameter>\n</fun",
        "<tool_call>\n<param", "<tool_call>\n<function=tools>\n<param", "<tool_call>\n" + JSON_WRITE,
        "<tool_call>\n" + JSON_WRITE + "\n</tool",
        '<tool_call>\n{"name": "write", "arguments": {"path": "b.md", "content"',
    )

    def test_recovery_off_leaves_what_it_streamed_as_answer_text(self):
        for text in self.HELD_ONLY_WHEN_RECOVERING:
            with self.subTest(text=text):
                self.check(text, text, (), CUT_REASONS, RECOVERY_OFF)

    def test_recovery_on_loses_the_cut_call(self):
        for text in self.HELD_ONLY_WHEN_RECOVERING:
            with self.subTest(text=text):
                self.check(text, "", (), CUT_REASONS, ((False, True),))

    def test_a_drifted_opener_that_was_never_read_as_a_call_is_answer_text(self):
        # A block no setting reads as a call was answer text while the turn ran and stays answer text at the cut: the
        # strip only ever touches what the parser was holding back.  A "<parameter=path>" opener inside the wrapper
        # names no tool, and "<=read> ... </para" is a drifted opener.
        for text in ("<=re", "<=read>\n<param", "<=read>\n<parameter=path>\n", "<rea", "<read>",
                     "<read>\n<parameter=path>\n", "<function:read>\n<param",
                     "<=read>\n<parameter=path>\na.py\n</parameter>",
                     "<=read>\n<parameter=path>\na.py\n</parameter>\n</fun",
                     "<read>\n<parameter=path>\na.py\n</parameter>",
                     "<function:read>\n<parameter=path>\na.py\n</parameter>",
                     "<=read>\n<parameter=path>\na.py\n</para", "<tool_call>\n<parameter=path>\na.py"):
            with self.subTest(text=text):
                self.kept_as_is(text)


class TheStripIsRelational(ServeCase):
    """The rules that hold over the whole dialect x shape x setting matrix, not only over the cases above."""

    def test_a_cut_answer_is_a_prefix_of_the_same_turn_at_a_natural_stop(self):
        bad = []
        for name, where, text, st, rec, step in matrix():
            natural = turn(text, "stop", stream_tools=st, recover=rec, step=step)
            for reason in CUT_REASONS:
                cut = turn(text, reason, stream_tools=st, recover=rec, step=step)
                if not natural.content.startswith(cut.content):
                    bad.append((name, where, st, rec, step, reason, natural.content, cut.content))
        self.assertEqual(bad, [], bad[:6])

    def test_only_call_markup_is_removed(self):
        removed = 0
        for name, where, text, st, rec, step in matrix():
            natural = turn(text, "stop", stream_tools=st, recover=rec, step=step)
            for reason in CUT_REASONS:
                cut = turn(text, reason, stream_tools=st, recover=rec, step=step)
                gone = natural.content[len(cut.content):]
                if gone:
                    self.assertIn("<", gone, (name, where, st, rec, step, reason, gone))
                    self.assertNotIn("Done.", gone, (name, where, st, rec, gone))    # prose is never removed
                    self.assertNotIn("\n\n", gone.lstrip(), (name, where, gone))     # nor the blank line before it
                    removed += 1
        self.assertGreater(removed, 500, "the matrix removed no markup at all")

    def test_the_strip_never_invents_a_call(self):
        for name, where, text, st, rec, step in matrix():
            natural = turn(text, "stop", stream_tools=st, recover=rec, step=step)
            for reason in CUT_REASONS:
                cut = turn(text, reason, stream_tools=st, recover=rec, step=step)
                self.assertLessEqual(len(cut.calls), len(natural.calls), (name, where, st, rec, cut.calls))
                self.assertEqual(cut.calls, natural.calls[:len(cut.calls)], (name, where, st, rec, cut.calls))

    def test_reasoning_and_the_parsers_own_state_are_untouched(self):
        for name, where, text, st, rec, step in matrix():
            natural = turn(text, "stop", stream_tools=st, recover=rec, step=step)
            for reason in CUT_REASONS:
                cut = turn(text, reason, stream_tools=st, recover=rec, step=step)
                with self.subTest(dialect=name, cut_at=where, reason=reason):
                    self.assertEqual(cut.reasoning, natural.reasoning)
                    self.assertEqual(cut.unread, natural.unread)
                    self.assertEqual(cut.notes, natural.notes)

    # The four dialects whose whole call sits in a wrapper the turn never closed.  With the arguments streamed, a
    # natural stop closes the argument object the native stream was building, a cut turn never sees that closer, so
    # the stream ends one brace short.  Measured the same at f62bc4ed and after the fix: 240 of the 3630 cut-vs-natural
    # comparisons with the arguments streamed (4 dialects x 2 whole-call shapes x 2 recovery settings x 3 feed chunk
    # sizes x 5 cut reasons) differ, and the strip changes none of them.
    ARGS_CLOSE_ONLY_AT_A_NATURAL_STOP = ("wrapper-no-wrapper-close", "loose-equals-in-wrapper",
                                          "loose-colon-in-wrapper", "loose-name-in-wrapper")

    def test_the_arguments_stream_is_untouched(self):
        changed = 0
        for name, where, text, st, rec, step in matrix():
            if not st:
                continue
            natural = turn(text, "stop", stream_tools=st, recover=rec, step=step)
            for reason in CUT_REASONS:
                cut = turn(text, reason, stream_tools=st, recover=rec, step=step)
                with self.subTest(dialect=name, cut_at=where, recover=rec, reason=reason):
                    if name in self.ARGS_CLOSE_ONLY_AT_A_NATURAL_STOP and where in ("complete", "prose-then-call"):
                        self.assertEqual(cut.args + "}", natural.args, (name, where, cut.args, natural.args))
                        changed += 1
                    else:
                        self.assertEqual(cut.args, natural.args, (name, where, rec, reason, cut.args))
        self.assertEqual(changed, 240, changed)

    def test_a_cut_answer_of_a_held_dialect_holds_no_call_markup(self):
        for name in HELD:
            for where, text in list(cut_shapes(BLOCKS[name]).items()) + [("complete", BLOCKS[name])]:
                if name in ("wrapper-no-wrapper-close",) and where == "complete":
                    continue                                  # covered by the unclosed-wrapper test
                for stream_tools, recover in ALL_FLAGS:
                    for reason in CUT_REASONS:
                        got = turn(text, reason, stream_tools=stream_tools, recover=recover)
                        with self.subTest(dialect=name, cut_at=where, reason=reason):
                            self.assertEqual(got.content, "", (name, where, got.content))


class ReasoningIsNotStripped(ServeCase):
    """A call written inside the reasoning is the model's own text, cut turn or not (#804, #1058, #530)."""

    CUT_CALL = READ[:len(READ) - 6]                            # ends inside </function>: the cut itself

    def test_a_call_cut_inside_the_reasoning_stays_in_the_reasoning(self):
        text = "Plan.\n\n<tool_call>\n" + self.CUT_CALL
        for stream_tools, recover in ALL_FLAGS:
            for reason in ALL_REASONS:
                with self.subTest(reason=reason, stream_tools=stream_tools, recover=recover):
                    got = turn(text, reason, thinking=True, stream_tools=stream_tools, recover=recover)
                    self.assertEqual(got.reasoning, text)
                    self.assertEqual(got.content, "")
                    self.assertEqual(got.calls, [])

    def test_the_answer_after_the_reasoning_loses_only_the_call(self):
        text = "Plan.\n</think>\n\n<tool_call>\n" + self.CUT_CALL
        for stream_tools, recover in ALL_FLAGS:
            for reason in CUT_REASONS:
                with self.subTest(reason=reason, stream_tools=stream_tools, recover=recover):
                    got = turn(text, reason, thinking=True, stream_tools=stream_tools, recover=recover)
                    self.assertEqual(got.content, "")
                    self.assertEqual(got.reasoning, "Plan.\n")
                    self.assertEqual(got.calls, [])
            self.assertEqual(turn(text, "stop", thinking=True, stream_tools=False, recover=recover).reasoning,
                             "Plan.\n")
        # At a natural stop the markup is the model's own text: answer text at stream_tools off, held arguments at
        # stream_tools on, exactly as before the fix.
        for recover in (False, True):
            self.check("Plan.\n</think>\n\n<tool_call>\n" + self.CUT_CALL, "<tool_call>\n" + self.CUT_CALL,
                       (), NATURAL_REASONS, ((False, recover),), STEPS, True)
            self.check("Plan.\n</think>\n\n<tool_call>\n" + self.CUT_CALL, "", (), ALL_REASONS,
                       ((True, recover),), STEPS, True)

    def test_prose_in_the_answer_survives_a_cut_after_the_reasoning(self):
        text = "Plan.\n</think>\n\nNow.\n\n<tool_call>\n" + self.CUT_CALL
        self.check(text, "Now.", (), CUT_REASONS, ALL_FLAGS, STEPS, True)
        for recover in (False, True):
            self.check(text, "Now.", (), ALL_REASONS, ((True, recover),), STEPS, True)
        for stream_tools, recover in ALL_FLAGS:
            got = turn(text, "stop", thinking=True, stream_tools=stream_tools, recover=recover)
            self.assertTrue(got.content.startswith("Now."), got.content)
            self.assertEqual(got.reasoning, "Plan.\n")

    def test_a_think_close_tag_is_markup_only_while_the_parser_is_reading_the_reasoning(self):
        # Two readings of the same bytes, pinned.  With the reasoning stream on, the parser is inside a reasoning
        # state when "</think>" arrives: "Plan." is reasoning, the answer is "Now.", and the cut turn loses only the
        # call it was writing.
        text = "Plan.\n</think>\n\nNow.\n\n<tool_call>\n" + self.CUT_CALL
        for stream_tools, recover in ALL_FLAGS:
            for reason in CUT_REASONS:
                with self.subTest(reason=reason, stream_tools=stream_tools, recover=recover):
                    got = turn(text, reason, thinking=True, stream_tools=stream_tools, recover=recover)
                    self.assertEqual(got.content, "Now.")
                    self.assertEqual(got.reasoning, "Plan.\n")
                    self.assertEqual(got.calls, [])
        # With the reasoning stream off the parser never enters a reasoning state, so "Plan.", "</think>" and "Now."
        # are one piece of answer text and the whole of it survives the cut.  That is what thinking off means - there
        # is no reasoning state for the tag to close - so it is the design of the parser, not a call markup leak.
        for stream_tools, recover in ALL_FLAGS:
            for reason in CUT_REASONS:
                with self.subTest(reason=reason, stream_tools=stream_tools, recover=recover):
                    got = turn(text, reason, thinking=False, stream_tools=stream_tools, recover=recover)
                    self.assertEqual(got.content, "Plan.\n</think>\n\nNow.")
                    self.assertEqual(got.reasoning, "")
                    self.assertEqual(got.calls, [])


class ACompleteCallInTheCut(ServeCase):
    """A call the model finished writing, in a wrapper the cut caught.  Pinned as it behaves today, before and after.

    These four dialects are the residual the fix leaves open, and it changes none of them: the function block inside
    is complete, but the ``<tool_call>`` holding it never got its closer, so from its opening tag to the end of the
    turn the text is call markup that opened and never closed.  A cut turn loses it - the content is empty and no
    ``tool_call`` arrives - even though a client could have run that call.  At a natural stop the same bytes do
    answer: with the call when the arguments are streamed, with the model's markup when they are not.  The live serve
    has the same shape at ``tool_choice=required`` today, where a truncated turn already returned empty content and
    no ``tool_calls``.  Whether a cut turn should promote a complete block to a call, or tell the client that it
    dropped one, is a v0.5.0 design question this lane records instead of answering.
    """

    DROPPED = ("wrapper-no-wrapper-close", "loose-equals-in-wrapper", "loose-colon-in-wrapper",
               "loose-name-in-wrapper")
    NORMALIZED = "<tool_call>\n" + READ                # a drifted opener is rewritten to the canonical one

    def test_a_whole_call_in_a_wrapper_the_cut_caught_is_dropped(self):
        for name in self.DROPPED:
            for stream_tools, recover in ALL_FLAGS:
                for reason in CUT_REASONS:
                    with self.subTest(dialect=name, reason=reason, stream_tools=stream_tools, recover=recover):
                        got = turn(BLOCKS[name], reason, stream_tools=stream_tools, recover=recover)
                        self.assertEqual(got.content, "")
                        self.assertEqual(got.calls, [])
                        # What the argument stream had already carried is still carried: the call is dropped, the
                        # bytes the parser was building are not.  One closing brace short of a whole object.
                        self.assertEqual(got.args, '{"path":"a.py"' if stream_tools else "")

    def test_the_same_bytes_at_a_natural_stop_answer_with_the_call_or_the_markup(self):
        for name in self.DROPPED:
            for recover in (False, True):
                self.check(BLOCKS[name], "", READ_CALL, NATURAL_REASONS, ((True, recover),))
                self.check(BLOCKS[name], self.NORMALIZED, (), NATURAL_REASONS, ((False, recover),))

    def test_prose_before_that_call_survives_and_the_call_is_still_dropped(self):
        for name in self.DROPPED:
            for stream_tools, recover in ALL_FLAGS:
                for reason in CUT_REASONS:
                    with self.subTest(dialect=name, reason=reason, stream_tools=stream_tools, recover=recover):
                        got = turn(PROSE + BLOCKS[name], reason, stream_tools=stream_tools, recover=recover)
                        self.assertEqual(got.content, CALLED)
                        self.assertEqual(got.calls, [])


class AForcedCallCutShortIsSilentlyDropped(ServeCase):
    """A reply the request forced to call, cut short: the drop the serve already had, pinned as it is today.

    For ``tool_choice`` "required" ``serve/frontend.py`` writes the opener itself (``tool_choice_opener`` puts
    ``<tool_call>`` in front of the model, plus ``<function=NAME>`` when the request declares exactly one tool), so a
    turn the token limit caught is always inside a call.  On the live v0.4.5 serve every such turn - ``max_tokens`` 6,
    12, 18 and 24 - answered with empty content and no ``tool_calls``, and so they do here, before this fix and after
    it: measured the same at ``f62bc4ed``.  Pinned so that changing it later is a decision rather than a side effect.
    Whether a dropped partial should surface something instead of nothing - the arguments the turn had built, or a call
    named as dropped - is a v0.5.0 design question this lane records rather than answers.
    """

    SERVER_OPENER = "<tool_call>\n"                                     # what the serve writes for a forced call
    OPENER_PLUS_NAME = "<tool_call>\n<function=get_weather>"          # ... and the model wrote the name
    CUT_INSIDE_A_PARAMETER = OPENER_PLUS_NAME + "\n<parameter=city"
    CUT_INSIDE_A_VALUE = OPENER_PLUS_NAME + "\n<parameter=city>\nOsaka"

    def test_a_forced_call_cut_short_answers_empty_with_no_call(self):
        for text in (self.SERVER_OPENER, self.OPENER_PLUS_NAME, self.CUT_INSIDE_A_PARAMETER, self.CUT_INSIDE_A_VALUE):
            self.check(text, "", (), CUT_REASONS, ALL_FLAGS, STEPS, False, WEATHER_TOOLS)

    def test_the_same_bytes_at_a_natural_stop_stay_answer_text(self):
        # the model's own end of turn keeps what it was given, as it did before this fix: only the arguments streamed
        # path holds the call back, and that is the pre-existing behaviour this lane does not touch
        for text in (self.SERVER_OPENER, self.OPENER_PLUS_NAME, self.CUT_INSIDE_A_PARAMETER, self.CUT_INSIDE_A_VALUE):
            for recover in (False, True):
                self.check(text, text, (), NATURAL_REASONS, ((False, recover),), STEPS, False, WEATHER_TOOLS)


class ProbeRowsAtTheParserLayer(ServeCase):
    """The text of the two live probe rows, through ``OutputParser``, with the tools the probe declared.

    This is the parser layer, not the HTTP gate.  The gate runs against the staged serve and is reported in section 7
    of the report: before the fix, ``tool_choice=auto`` with ``max_tokens=6`` answered with
    ``<tool_call>\\n<function=get_weather`` at ``finish_reason=length``, and with ``max_tokens=24`` it answered with a
    whole terminated block, 5 markup hits, ``finish_reason=length`` and no ``tool_calls``.  These are those two turns
    as the parser produced them, so the fix is pinned where it lives.  The finish reason comes from
    ``serve/server.py``, which this lane does not touch: such a turn still reports "length".
    """

    ROW6 = "<tool_call>\n<function=get_weather"
    ROW24 = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>"
    WEATHER_CALL = [["get_weather", {"city": "Osaka"}]]

    def test_the_six_token_row_answers_with_nothing(self):
        self.check(self.ROW6, "", (), CUT_REASONS, ALL_FLAGS, STEPS, False, WEATHER_TOOLS)
        self.check(self.ROW6, self.ROW6, (), NATURAL_REASONS, ALL_FLAGS, STEPS, False, WEATHER_TOOLS)

    def test_the_twentyfour_token_row_answers_with_nothing(self):
        self.check(self.ROW24, "", (), CUT_REASONS, ALL_FLAGS, STEPS, False, WEATHER_TOOLS)
        for recover in (False, True):
            self.check(self.ROW24, "", self.WEATHER_CALL, NATURAL_REASONS, ((True, recover),), STEPS, False,
                       WEATHER_TOOLS)
            self.check(self.ROW24, self.ROW24, (), NATURAL_REASONS, ((False, recover),), STEPS, False,
                       WEATHER_TOOLS)


class CutCallMarkupIsGatedOnTheReason(unittest.TestCase):
    """Unit contracts for the helper the two end-of-turn paths use (serve/frontend.py)."""

    def test_a_natural_stop_returns_the_text_it_is_given(self):
        for text in ("<tool_call>\n<function=", "<tool", "</tool_cal", "Let me look.\n\n<tool_call>",
                     "<tool_call>\n" + READ, "See <https://example.com/a?b=c", "<tool_call>\n" + JSON_WRITE,
                     "<fun", "<=re", "<read>", ""):
            for reason in NATURAL_REASONS:
                with self.subTest(text=text, reason=reason):
                    self.assertEqual(cut_call_markup(text, reason), text)

    def test_a_cut_turn_keeps_only_the_whitespace_held_ahead_of_the_markup(self):
        for text, want in (("<tool_call>\n<function=", ""),
                           ("\n\n<tool_call>\n<function=", "\n\n"),
                           ("  \n<tool_call>\n<function=read>", "  \n"),
                           ("</tool", ""), ("</tool_cal", ""), ("</tool_call", ""), ("</function", ""),
                           ("</parameter", ""), ("<fun", ""), ("<=re", ""), ("<read>", ""),
                           ("<tool_call>\n<parameter=path>\na.py", ""), ("<tool_call>", ""),
                           ('<tool_call>\n{"name": "write"', ""),
                           ("<tool_call>\n" + READ, ""),                      # whole call, wrapper never closed
                           ("<tool_call>\n" + JSON_WRITE, ""),
                           ('<tool_call>\n{"name": "write", "arguments": {"path": "b.md", "content"', "")):
            for reason in CUT_REASONS:
                with self.subTest(text=text, reason=reason):
                    self.assertEqual(cut_call_markup(text, reason), want)

    def test_markup_with_prose_after_it_is_kept(self):
        for text in ("<tool_call>\n" + READ + "\nDone.",
                     "<tool_call>\n" + READ + "\nwhich is the JSON form.",
                     "<tool_call>\n" + JSON_WRITE + "\nwhich is the JSON form.",
                     "Let me look.\n\n<tool_call>", "See <https://example.com/a?b=c",
                     "<tool_call> is the marker.", "a < b and c > d"):
            for reason in CUT_REASONS:
                with self.subTest(text=text, reason=reason):
                    self.assertEqual(cut_call_markup(text, reason), text)

    def test_the_helper_is_only_used_at_the_end_of_a_turn(self):
        # Nothing is stripped mid-turn: the same text fed to the parser keeps its markup until finish().
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=False, recover=False)
        held = []
        for ch in "<tool_call>\n<function=":
            held += p.feed(ch)
        self.assertEqual(held, [])                                   # everything is still in the parser's buffer
        flushed = p.finish("length")
        self.assertEqual("".join(e.text or "" for e in flushed if e.kind == "content"), "")
        self.assertEqual([e for e in flushed if e.kind == "tool_call"], [])
        self.assertEqual(p.unread, 0)


if __name__ == "__main__":
    unittest.main()
