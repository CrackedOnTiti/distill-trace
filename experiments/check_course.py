"""Check that bench.py reproduces the course benchmark exactly.

Needs a local copy of the course code (dataset.py and its data/mnist_cache.npz):

    python experiments/check_course.py /path/to/course/code
"""

import os
import sys

import numpy as np

import bench


def main(course_dir: str) -> int:
    sys.path.insert(0, course_dir)
    os.chdir(course_dir)
    import dataset  # course file, not part of this repository

    c = dataset.load_benchmark()
    b = bench.load()
    checks = {
        "mapping": np.array_equal(c["mapping"], b["mapping"]),
        "teacher images": np.array_equal(c["victim_train"]["images"], b["teacher_x"]),
        "teacher labels": np.array_equal(c["victim_train"]["labels"], b["teacher_y"]),
        "query pool": np.array_equal(c["query_pool"]["images"], b["pool_x"]),
        "hidden test": np.array_equal(c["hidden_test"]["images"], b["test_x"]),
        "hidden labels": np.array_equal(c["hidden_test"]["labels"], b["test_y"]),
    }
    t = dataset.train_victim_model(c["victim_train"]["images"], c["victim_train"]["labels"])
    pc = t.predict_proba(dataset.images_to_flat(c["hidden_test"]["images"]))
    pb = bench.teacher_proba(b["test_x"])
    checks["teacher outputs"] = bool(np.allclose(pc / pc.sum(1, keepdims=True), pb))
    for k, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
