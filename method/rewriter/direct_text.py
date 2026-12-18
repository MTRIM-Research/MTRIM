import os, json, sys, time, random
from pathlib import Path
from common import OUT, BASE, save, sha, sig, open_local, generate, tokenize, chat

SYSTEM = "Rewrite the entire conversation as one concise English robot instruction. Carry out the user's final intent, retaining all details still in force. Return only that instruction."


def prompt(tok, text):
    return tokenize(tok, chat(SYSTEM, text))
