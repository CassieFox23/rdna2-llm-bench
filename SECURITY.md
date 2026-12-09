# Security

## Reporting a problem

Use the private report form: this repository's **Security** tab, then **Report a vulnerability**. Only the maintainer can read it. Please don't open a public issue for a security problem.

What counts:

- a secret, token, private file or personal detail in the repo or its history
- a script in `bench/` that writes outside the folders [DISCLAIMER.md](DISCLAIMER.md) names, sends something over the network on its own, or runs a command you didn't give it
- a pinned package in `bench/unsloth/` with a known security problem

A wrong number or a step that doesn't work on your machine isn't a security problem; open a normal issue for that.

## What to expect

This is a hobby project kept by one person. A first reply usually comes within a week. Only the latest commit on the default branch is supported.
