"""Regression tests for the node -> text projection.

Run from the repo root:  python -m unittest discover tests
"""

import random
import sys
import unittest
from pathlib import Path

from lxml import html

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web2text import (
    extract_text_direct,
    extract_text_from_nodes,
    extract_text_from_nodes_adaptive,
)

NESTED = "<li>1 <em>2 <a>3</a> 4</em> 5</li>"


def project(fn, markup, selected=None):
    """Run *fn* on *markup*; *selected* is a set of tags, None selects everything."""
    root = html.fragment_fromstring(markup)
    nodes = list(root.iter())
    labels = [int(selected is None or el.tag in selected) for el in nodes]
    return fn(nodes, labels).split("\n")


class DocumentOrder(unittest.TestCase):
    """A tail follows the element's whole subtree, not its opening text."""

    def test_nested_inline_tags(self):
        for fn in (extract_text_from_nodes, extract_text_from_nodes_adaptive):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(project(fn, NESTED), list("12345"))

    def test_nested_inline_tags_from_labeled_tree(self):
        root = html.fragment_fromstring(NESTED)
        for el in root.iter():
            el.set("data-label", "content")
        self.assertEqual(extract_text_direct(root).split("\n"), list("12345"))

    def test_rejected_node_drops_only_its_own_text_and_tail(self):
        out = project(extract_text_from_nodes_adaptive, NESTED, {"li", "a"})
        self.assertEqual(out, ["1", "3", "4"])

    def test_random_trees_match_the_source_text(self):
        rng = random.Random(0)

        def build(depth):
            word = lambda: f" w{rng.randrange(10**6)} " if rng.random() < 0.7 else ""
            kids = "".join(build(depth - 1) + word() for _ in range(rng.randrange(4) if depth else 0))
            return f"<span>{word()}{kids}</span>"

        for _ in range(200):
            root = html.fragment_fromstring(f"<div>{build(4)}</div>")
            nodes = list(root.iter())
            out = extract_text_from_nodes_adaptive(nodes, [1] * len(nodes))
            self.assertEqual(out.split(), "".join(root.itertext()).split())


class FallbackRule(unittest.TestCase):
    """Low own-text ratio: inline text is recovered, each piece once and in order."""

    FILLER = "<p>" + "x " * 40 + "</p>"

    def test_nested_selected_nodes_do_not_repeat_text(self):
        markup = f"<div><span>one</span> two {self.FILLER}</div>"
        self.assertEqual(
            project(extract_text_from_nodes_adaptive, markup, {"div", "span"}),
            ["one", "two"],
        )

    def test_recovered_text_is_in_document_order(self):
        markup = f"<div>one <span>two <a>three</a> four</span> five {self.FILLER} six</div>"
        self.assertEqual(
            project(extract_text_from_nodes_adaptive, markup, {"div", "a"}),
            ["one", "two", "three", "four", "five", "six"],
        )

    def test_unselected_block_text_stays_out(self):
        markup = f"<div>one {self.FILLER}</div>"
        self.assertEqual(
            project(extract_text_from_nodes_adaptive, markup, {"div"}), ["one"]
        )


class EmptyInput(unittest.TestCase):
    def test_no_nodes_or_no_selection(self):
        for fn in (extract_text_from_nodes, extract_text_from_nodes_adaptive):
            self.assertEqual(fn([], []), "")
            self.assertEqual(project(fn, NESTED, set()), [""])


if __name__ == "__main__":
    unittest.main()
