import unittest
from . import guard_adapter


class GuardAdapterTests(unittest.TestCase):
    def test_disappearing_name_restarts_entire_scan(self):
        calls=[]
        def scan(*roots):
            calls.append(roots)
            if len(calls)==1:raise FileNotFoundError(2,'atomic name disappeared')
            return {'allocated_bytes':123}
        result=guard_adapter.scan_retry(scan,('data','all-attempts'),delay=0)
        self.assertEqual(calls,[('data','all-attempts')]*2)
        self.assertEqual(result['measured_allocated_bytes'],123)

    def test_persistent_failure_is_not_suppressed(self):
        def scan(*roots):raise FileNotFoundError(2,'persistent')
        with self.assertRaises(FileNotFoundError):guard_adapter.scan_retry(scan,('x',),delay=0)

    def test_other_io_errors_fail_immediately(self):
        calls=[]
        def scan(*roots):calls.append(1);raise PermissionError(13,'denied')
        with self.assertRaises(PermissionError):guard_adapter.scan_retry(scan,('x',),delay=0)
        self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
