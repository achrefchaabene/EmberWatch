from types import SimpleNamespace
from unittest.mock import patch
from src.false_alarms import roi_extractor


def test_windows_stat_and_fstat_creation_time_are_comparable():
    common = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_birthtime_ns=5)
    by_path = SimpleNamespace(**common, st_ctime_ns=5)
    by_handle = SimpleNamespace(**common, st_ctime_ns=9)
    with patch.object(roi_extractor, 'os', SimpleNamespace(name='nt')):
        assert roi_extractor.file_identity(by_path) == roi_extractor.file_identity(by_handle)
        changed = SimpleNamespace(**dict(common, st_mtime_ns=10), st_ctime_ns=9)
        assert roi_extractor.file_identity(by_path) != roi_extractor.file_identity(changed)


def test_posix_change_time_is_still_checked():
    common = dict(st_dev=1, st_ino=2, st_size=3, st_mtime_ns=4, st_birthtime_ns=5)
    with patch.object(roi_extractor, 'os', SimpleNamespace(name='posix')):
        assert roi_extractor.file_identity(SimpleNamespace(**common, st_ctime_ns=5)) != \
               roi_extractor.file_identity(SimpleNamespace(**common, st_ctime_ns=9))
