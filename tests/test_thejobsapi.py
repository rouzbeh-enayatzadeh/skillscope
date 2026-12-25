import os
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts import thejobsapi_daily as source
from src import adzuna

JOB = dict(id=1, title="Data Analyst", organization="Example", posted_at=date.today().isoformat(),
           url="https://example.org/job", locations=[dict(country="US", state="NY", city="Albany")],
           salary=dict(period="YEAR", currency="USD", min=80000, max=110000))


def page(jobs, cursor=None):
    return Mock(status_code=200, json=lambda: {"jobs": jobs, "next_cursor": cursor})


@patch.object(source.requests, "get")
class CollectorTest(unittest.TestCase):
    def test_sample_is_keyless_and_follows_empty_pages(self, get):
        get.side_effect = [page([], "a"), page([JOB, JOB, {}, None, dict(JOB, country="CA")], "a")]
        with patch.dict(os.environ, THEJOBSAPI_KEY="ignored"):
            rows = source.collect()
        self.assertEqual([r["adzuna_id"] for r in rows], ["tja-1"])
        self.assertEqual(get.call_count, 2)
        self.assertTrue(get.call_args.args[0].endswith("/demo/jobs"))
        self.assertEqual(get.call_args.kwargs["headers"], {})
        self.assertEqual(get.call_args.kwargs["params"], {"cursor": "a", "limit": 100})

    def test_account_saves_once_and_loads_in_app(self, get):
        get.return_value = page([JOB, dict(JOB, id=2, salary=dict(JOB["salary"], period="MONTH"))])
        with TemporaryDirectory() as tmp, patch.object(source, "FOLDER", Path(tmp)), \
                patch.dict(os.environ, THEJOBSAPI_KEY="test"), patch("sys.argv", ["collect", "--account"]):
            source.main()
            source.main()
            files = list(Path(tmp).glob("*.csv"))
            self.assertEqual(len(files), 1)
            df = adzuna.prepare(adzuna.load_saved(files))
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer test"})
        self.assertEqual(get.call_args.kwargs["params"]["country"], "US")
        self.assertEqual(df["state"].tolist(), ["NY", "NY"])
        self.assertEqual(df["salary_type"].tolist(), ["posted", "none"])

    def test_weekly_pay_and_ceilings_stay_out_of_annual_midpoints(self, get):
        weekly = dict(JOB["salary"], period="WEEK", min=1200, max=1500)
        for pay, text in [(weekly, "$1,200 – $1,500 per week"),
                          (dict(weekly, min=0), "Up to $1,500 per week"),
                          (dict(JOB["salary"], min=0), "Up to $110,000 per year")]:
            row = source.flatten(dict(JOB, salary=pay))
            self.assertEqual(row["posted_pay"], text)
            self.assertIsNone(row["salary_min"])
            self.assertIsNone(row["salary_max"])

    def test_account_caps_records_and_calls(self, get):
        get.side_effect = [page([JOB] * 98, "a"), page([JOB] * 2, "b")]
        source.collect("test")
        self.assertEqual(get.call_args.kwargs["params"]["limit"], 2)
        get.side_effect = [page([], str(i)) for i in range(5)]
        source.collect("test")
        self.assertEqual(get.call_count, 7)

    def test_http_errors_and_timeouts_stop_without_printing_secrets(self, get):
        for status in (401, 402, 403, 429, 503):
            get.return_value = Mock(status_code=status, text="private")
            with self.assertRaisesRegex(SystemExit, str(status)) as err:
                source.collect("private")
            self.assertNotIn("private", str(err.exception))
        get.return_value.json.return_value = {"quota_exceeded": "job"}
        get.return_value.status_code = 429
        with self.assertRaisesRegex(SystemExit, "allowance exhausted"):
            source.collect("private")
        get.side_effect = source.requests.Timeout("private")
        with self.assertRaises(SystemExit) as err:
            source.collect("private")
        self.assertNotIn("private", str(err.exception))
