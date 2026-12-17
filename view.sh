#!/usr/bin/env bash

cd "$(dirname "$0")" || exit 1
export LANG="${LANG:-en_US.UTF-8}"
source "$(brew --prefix)/opt/chruby/share/chruby/chruby.sh"
chruby 3.3.6 || exit 1
bundle exec jekyll serve
