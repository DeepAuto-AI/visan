"""The attention diagnostic of Section 5.3 (Appendix D).

capture.py        the last-row capture hook, the scenario token span, and the token position of
                  each forecast value
last_row.py       the attention function for Qwen3.5 that computes only the last-row weights
exaone_patch.py   registers EXAONE-4.5's text config with Hugging Face Transformers

Import each module directly: scripts/serve_exaone.py needs only exaone_patch.py.
"""
