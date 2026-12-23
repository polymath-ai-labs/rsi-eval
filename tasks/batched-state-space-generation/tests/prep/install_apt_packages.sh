#!/bin/sh
set -eu

me=install_apt_packages.sh
attempts=${APT_ATTEMPTS:-5}
backoff=${APT_BACKOFF_S:-15}
snapshot=${APT_SNAPSHOT:-}
fallback=${APT_FALLBACK:-}

case $attempts in '' | *[!0-9]* | 0*) echo "$me: APT_ATTEMPTS must be a positive integer" >&2; exit 2 ;; esac
case $backoff in '' | *[!0-9]* | 0?*) echo "$me: APT_BACKOFF_S must be a whole number of seconds" >&2; exit 2 ;; esac
if [ "$backoff" -gt 120 ]; then backoff=120; fi
case $fallback in '' | live) ;; *) echo "$me: APT_FALLBACK must be unset or 'live'" >&2; exit 2 ;; esac
if [ $# -eq 0 ]; then
    echo "$me: name at least one package" >&2
    exit 2
fi

export DEBIAN_FRONTEND=noninteractive

try() {
    label=$1
    shift
    n=1
    wait_s=$backoff
    while :; do
        if apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any "$@" update \
            && apt-get -o Acquire::Retries=3 "$@" install -y --no-install-recommends $packages; then
            return 0
        fi
        if [ "$n" -ge "$attempts" ]; then
            echo "$me: $label: attempt $n of $attempts failed; giving up on this source" >&2
            return 1
        fi
        echo "$me: $label: attempt $n of $attempts failed; retrying in ${wait_s}s" >&2
        sleep "$wait_s"
        n=$((n + 1))
        wait_s=$((wait_s * 2))
        if [ "$wait_s" -gt 120 ]; then wait_s=120; fi
    done
}

set -f
packages=$*

if [ -n "$snapshot" ]; then
    if try "snapshot $snapshot" --snapshot "$snapshot"; then
        source="ubuntu snapshot $snapshot"
    elif [ "$fallback" = live ]; then
        echo "$me: snapshot $snapshot unavailable after $attempts attempts; APT_FALLBACK=live, using the regular mirror" >&2
        try "regular mirror" || exit 1
        source="regular mirror (snapshot $snapshot unavailable)"
    else
        echo "$me: snapshot $snapshot unavailable after $attempts attempts; set APT_FALLBACK=live to allow the regular mirror" >&2
        exit 1
    fi
else
    try "regular mirror" || exit 1
    source="regular mirror"
fi

if [ -n "${APT_RECORD:-}" ]; then
    {
        echo "source: $source, built $(date -u +%Y-%m-%dT%H:%MZ)"
        dpkg-query -W -f='${Package}=${Version}\n'
    } > "$APT_RECORD"
fi
if [ "${APT_KEEP_LISTS:-}" != 1 ]; then
    set +f  # the package list is done; the lists glob must expand
    rm -rf /var/lib/apt/lists/*
fi
echo "$me: installed from $source" >&2
