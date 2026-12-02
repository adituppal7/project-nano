import unittest

from nano.export import DEFAULT_SQL, assert_read_only


class ReadOnlyGuard(unittest.TestCase):
    def test_the_export_query_passes(self):
        assert_read_only(DEFAULT_SQL.read_text(encoding="utf-8"))

    def test_writes_are_refused(self):
        for sql in ["delete from tickets",
                    "select 1; drop table vehicles",
                    "with x as (delete from tickets returning *) select * from x",
                    "update vehicles set deleted_at = now()",
                    "select set_config('role', 'service_role', false); select 1"]:
            with self.assertRaises(ValueError, msg=sql):
                assert_read_only(sql)

    def test_words_inside_comments_and_strings_are_ignored(self):
        assert_read_only("-- never delete anything\nselect 'drop table' as note, updated_at from t;")


if __name__ == "__main__":
    unittest.main()
