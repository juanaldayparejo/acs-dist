#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# acs - Python package to process observations from TGO/ACS
# latmos.download - Functions to download the files from the LATMOS FTP site
#
# Copyright (C) 2026 Juan Alday
#
# ACS is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

import getpass
import logging
import math
import os
import posixpath
import re
import stat
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


__all__ = ["download_acs_mir"]


HOSTNAME = "sftp.latmos.ipsl.fr"
PORT = 22
USERNAME = "sftpacs"
REMOTE_DIRECTORY = "/MIR_2"
TIMEOUT = 60

LOG = logging.getLogger(__name__)

# Example: MIR_2B_ORB001839_N1_E_P1_00B00_F.fits.fz
FILENAME_PATTERN = re.compile(
    r"^MIR_2[^_/\\]*_ORB(\d+)_[^_/\\]+_[^_/\\]+_"
    r"[^_/\\]+_([^_/\\]+)_[^_/\\]+\.fits\.fz$"
)


@contextmanager
def _sftp_connect(hostname, port, username, password, known_hosts=None):
    """Open and reliably close an authenticated SSH/SFTP connection."""
    import paramiko

    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys()
        if known_hosts is not None:
            ssh.load_host_keys(os.path.expanduser(known_hosts))
        # Never silently trust an unknown server key.
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            hostname,
            port=port,
            username=username,
            password=password,
            allow_agent=False,
            look_for_keys=False,
            timeout=TIMEOUT,
            banner_timeout=TIMEOUT,
            auth_timeout=TIMEOUT,
        )
        with ssh.open_sftp() as sftp:
            sftp.get_channel().settimeout(TIMEOUT)
            yield sftp


def _file_metadata(attributes):
    """Return size and integer modification time (SFTP v3 precision)."""
    if attributes.st_size is None or attributes.st_mtime is None:
        raise OSError("Remote file is missing size or modification time")
    return attributes.st_size, int(attributes.st_mtime)


def _download_needed(local_path, remote_attributes, only_newer=False):
    """Check if a file is missing, has changed, or is incomplete."""
    remote_size, remote_mtime = _file_metadata(remote_attributes)
    try:
        local_stat = local_path.stat()
    except FileNotFoundError:
        return "missing"

    if not stat.S_ISREG(local_stat.st_mode):
        raise OSError(f"Local destination is not a regular file: {local_path}")

    if local_stat.st_size != remote_size:
        return "size differs"

    local_mtime = int(local_stat.st_mtime)
    if remote_mtime > local_mtime:
        return "remote is newer"
    if not only_newer and remote_mtime != local_mtime:
        return "modification time differs"

    return None


def _download_file(sftp, remote_path, local_path, remote_attributes):
    """Download atomically, verify metadata, and preserve remote mtime."""
    expected_size, expected_mtime = _file_metadata(remote_attributes)

    # Create the temporary file in the same filesystem as the destination.
    # An interrupted transfer must never replace a previously valid file.
    temporary_path = local_path.with_name(
        f".{local_path.name}.{uuid.uuid4().hex}.part"
    )
    # Use the normal creation mode, subject to the process umask.
    fd = os.open(temporary_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    os.close(fd)

    try:
        sftp.get(remote_path, str(temporary_path))

        if temporary_path.stat().st_size != expected_size:
            raise OSError(f"Incomplete download: {local_path.name}")

        # Detect changes on the server while the download was in progress.
        after = sftp.stat(remote_path)
        if _file_metadata(after) != (expected_size, expected_mtime):
            raise OSError(f"Remote file changed during transfer: {local_path.name}")

        # Keep the original mtime so future runs can compare timestamps.
        os.utime(temporary_path, (time.time(), expected_mtime))
        # Preserve local permissions when replacing an existing mirror file.
        if local_path.is_file():
            os.chmod(temporary_path, stat.S_IMODE(local_path.stat().st_mode))
        os.replace(temporary_path, local_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def download_acs_mir(
    local_directory,
    remote_directory=REMOTE_DIRECTORY,
    orbit_min=0,
    orbit_max=math.inf,
    grating_position=None,
    *,
    hostname=HOSTNAME,
    port=PORT,
    username=USERNAME,
    password=None,
    prompt_password=False,
    known_hosts=None,
    workers=4,
    retries=3,
    only_newer=False,
    dry_run=False,
):
    """Mirror files and return counts of selected, copied, skipped and failed.

    Orbit bounds are inclusive. grating_position may be None, a string,
    or a sequence of strings. By default, changed timestamps in either
    direction or different sizes trigger a download. With only_newer=True,
    an older remote file of the same size is skipped.

    Each worker uses its own SFTP connection. No local files are deleted.
    Passwords are supplied explicitly or through ACS_SFTP_PASSWORD; set
    prompt_password=True to prompt if neither is supplied.

    The returned dictionary contains selected, planned, copied, skipped and
    failed counts; individual file errors are logged and listed in errors.
    A failure to connect or scan the remote directory raises an exception.
    Logging configuration is left to the calling application.
    """
    if orbit_min < 0 or orbit_max < orbit_min:
        raise ValueError("Invalid orbit range")
    if workers < 1 or retries < 1:
        raise ValueError("workers and retries must be at least 1")

    if grating_position is None:
        positions = None
    elif isinstance(grating_position, str):
        positions = {grating_position.upper()}
    else:
        positions = {p.upper() for p in grating_position}

    if password is None:
        password = os.environ.get("ACS_SFTP_PASSWORD")
    if password is None and prompt_password:
        password = getpass.getpass("ACS SFTP password: ")
    if password is None:
        raise ValueError("Provide password, set ACS_SFTP_PASSWORD, or enable prompt_password")

    local_directory = Path(local_directory).expanduser()
    if not dry_run:
        local_directory.mkdir(parents=True, exist_ok=True)

    def connect():
        return _sftp_connect(hostname, port, username, password, known_hosts)

    summary = dict(selected=0, copied=0, skipped=0, failed=0, planned=0, errors={})
    pending = []

    with connect() as sftp:
        entries = sftp.listdir_attr(remote_directory)
        for entry in sorted(entries, key=lambda x: x.filename):
            match = FILENAME_PATTERN.fullmatch(entry.filename)
            if match is None:
                continue
            if entry.st_mode is not None and not stat.S_ISREG(entry.st_mode):
                continue

            orbit = int(match.group(1))
            position = match.group(2).upper()
            if not orbit_min <= orbit <= orbit_max:
                continue
            if positions is not None and position not in positions:
                continue

            summary["selected"] += 1
            try:
                reason = _download_needed(
                    local_directory / entry.filename, entry, only_newer
                )
            except OSError as exc:
                LOG.error("%s: %s", entry.filename, exc)
                summary["failed"] += 1
                summary["errors"][entry.filename] = str(exc)
                continue

            if reason is None:
                LOG.debug("Up to date: %s", entry.filename)
                summary["skipped"] += 1
            else:
                LOG.info("%s: %s", entry.filename, reason)
                pending.append(entry.filename)

    summary["planned"] = len(pending)
    LOG.info("Selected %d files; %d require transfer",
             summary["selected"], len(pending))
    if dry_run or not pending:
        return summary

    def copy_batch(filenames):
        # Keep one connection per worker and reconnect after any failure.
        copied = skipped = failed = 0
        errors = {}
        index = 0
        attempt = 0
        while index < len(filenames):
            try:
                with connect() as sftp:
                    while index < len(filenames):
                        filename = filenames[index]
                        remote_path = posixpath.join(remote_directory, filename)
                        local_path = local_directory / filename

                        # Recheck the latest metadata before transferring.
                        attributes = sftp.stat(remote_path)
                        reason = _download_needed(local_path, attributes, only_newer)
                        if reason is None:
                            skipped += 1
                        else:
                            LOG.info("Downloading %s (%s)", filename, reason)
                            _download_file(sftp, remote_path, local_path, attributes)
                            LOG.info("Completed %s", filename)
                            copied += 1
                        index += 1
                        attempt = 0
            except Exception as exc:
                if index >= len(filenames):
                    break
                attempt += 1
                LOG.warning("%s: attempt %d/%d failed: %s",
                            filenames[index], attempt, retries, exc)
                if attempt >= retries:
                    failed += 1
                    errors[filenames[index]] = str(exc)
                    index += 1
                    attempt = 0
                else:
                    time.sleep(min(2 ** attempt, 30))
        return copied, skipped, failed, errors

    nworkers = min(workers, len(pending))
    batches = [pending[i::nworkers] for i in range(nworkers)]
    with ThreadPoolExecutor(max_workers=nworkers) as executor:
        for copied, skipped, failed, errors in executor.map(copy_batch, batches):
            summary["copied"] += copied
            summary["skipped"] += skipped
            summary["failed"] += failed
            summary["errors"].update(errors)

    return summary
