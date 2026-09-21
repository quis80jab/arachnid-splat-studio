import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = Path(__file__).with_name('run_mac_comparison.py')


class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = self.root / 'fake.py'
        self.fake.write_text('''import json, os, sys, time
from pathlib import Path
mode=sys.argv[1]; report=Path(sys.argv[sys.argv.index('--report')+1])
if mode == 'timeout':
    Path(sys.argv[2]).write_text(str(os.getpid()))
    time.sleep(20)
elif mode == 'missing': pass
elif mode == 'empty': report.touch()
elif mode == 'oversize': report.write_text('x'*2048)
elif mode == 'logsize': print('x'*2048); report.write_text('{}\\n')
elif mode == 'link':
    seed=report.parent/'seed'; seed.write_text('{}\\n'); report.symlink_to(seed)
else:
    report.open('x').write(json.dumps({'failures':int(mode)})+'\\n')
    print('comparison finished')
    sys.exit(int(mode))
''')

    def command(self, mode='0', options=(), extra=()):
        return [sys.executable, str(SCRIPT), '--reports-dir', str(self.root / 'reports'),
                '--name', 'primitive-normal', *options, '--', sys.executable,
                str(self.fake), mode, *extra]

    def attempt(self, mode='0', options=()):
        r = subprocess.run(self.command(mode, options), capture_output=True, text=True, timeout=5)
        records = sorted((self.root / 'reports').glob('*/attempt.json'))
        self.assertEqual(len(records), 1)
        return r, json.loads(records[0].read_text())

    def test_success_and_repeat_preserve_distinct_evidence(self):
        first = subprocess.run(self.command(), capture_output=True, timeout=5)
        paths = list((self.root / 'reports').glob('*/attempt.json'))
        original = paths[0].read_bytes()
        second = subprocess.run(self.command(), capture_output=True, timeout=5)
        self.assertEqual((first.returncode, second.returncode), (0, 0))
        self.assertEqual(len(list((self.root / 'reports').glob('*/attempt.json'))), 2)
        self.assertEqual(paths[0].read_bytes(), original)
        record = json.loads(original)
        self.assertTrue(record['accepted'] and record['completed'] and record['ownedChildReaped'])
        self.assertEqual(len(record['reportSha256']), 64)

    def test_numeric_failure_stays_failed_and_keeps_report(self):
        r, record = self.attempt('1')
        self.assertEqual(r.returncode, 1)
        self.assertTrue(record['completed'])
        self.assertFalse(record['accepted'])
        self.assertEqual(json.loads(Path(record['report']).read_text())['failures'], 1)

    def test_refusal_stays_refusal(self):
        r, record = self.attempt('2')
        self.assertEqual(r.returncode, 2)
        self.assertFalse(record['accepted'])

    def test_absent_empty_symlink_reports_refuse(self):
        for mode in ('missing', 'empty', 'link'):
            with self.subTest(mode=mode):
                cmd = self.command(mode)
                cmd[cmd.index('--reports-dir') + 1] = str(self.root / mode)
                r = subprocess.run(cmd, capture_output=True, timeout=5)
                record = json.loads(next((self.root / mode).glob('*/attempt.json')).read_text())
                self.assertEqual(r.returncode, 2)
                self.assertFalse(record['accepted'])

    def test_report_limit(self):
        r, record = self.attempt('oversize', ('--report-limit', '1024'))
        self.assertEqual(r.returncode, 2)
        self.assertIn('report limit', record['error'])

    def test_log_limit(self):
        r, record = self.attempt('logsize', ('--log-limit', '1024'))
        self.assertEqual(r.returncode, 2)
        self.assertIn('log limit', record['error'])

    def test_timeout_reaps_child(self):
        marker = self.root / 'child.pid'
        r = subprocess.run(self.command('timeout', ('--timeout', '.3'), (str(marker),)),
                           capture_output=True, timeout=5)
        record = json.loads(next((self.root / 'reports').glob('*/attempt.json')).read_text())
        self.assertEqual(r.returncode, 2)
        self.assertIn('time limit', record['error'])
        self.assertTrue(record['ownedChildReaped'])
        with self.assertRaises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)

    def test_signal_reaps_child_and_retains_partial_evidence(self):
        marker = self.root / 'child.pid'
        child = subprocess.Popen(self.command('timeout', extra=(str(marker),)),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 3
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(marker.exists())
            child.send_signal(signal.SIGTERM)
            child.communicate(timeout=3)
            self.assertEqual(child.returncode, 2)
            record = json.loads(next((self.root / 'reports').glob('*/attempt.json')).read_text())
            self.assertIn('signal', record['error'])
            self.assertTrue(record['ownedChildReaped'])
            with self.assertRaises(ProcessLookupError):
                os.kill(int(marker.read_text()), 0)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate()

    def test_invalid_admission_never_starts_child(self):
        for options in (('--timeout', 'nan'), ('--timeout', '0'), ('--name', '../escape'),
                        ('--report-limit', '0')):
            with self.subTest(options=options):
                r = subprocess.run(self.command(options=options), capture_output=True, timeout=5)
                self.assertEqual(r.returncode, 2)
                self.assertFalse((self.root / 'reports').exists())


if __name__ == '__main__':
    unittest.main()
