CREATE TABLE IF NOT EXISTS departments (
    dept_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS classes (
    class_id INTEGER PRIMARY KEY,
    dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
    name TEXT NOT NULL,
    UNIQUE (dept_id, name)
);

CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    class_id INTEGER NOT NULL REFERENCES classes(class_id),
    dept_id INTEGER NOT NULL REFERENCES departments(dept_id),
    batch TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    student_id TEXT UNIQUE REFERENCES students(student_id),
    role TEXT NOT NULL CHECK (role IN ('student', 'admin')),
    password_hash TEXT NOT NULL,
    CHECK (role != 'student' OR student_id IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS courses (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    credits REAL CHECK (credits IS NULL OR credits >= 0),
    grading_type TEXT CHECK (grading_type IS NULL OR grading_type IN ('absolute', 'relative')),
    course_type TEXT
);

CREATE TABLE IF NOT EXISTS enrollments (
    student_id TEXT NOT NULL REFERENCES students(student_id),
    course_code TEXT NOT NULL REFERENCES courses(code),
    semester TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    PRIMARY KEY (student_id, course_code, semester, attempt)
);

CREATE TABLE IF NOT EXISTS exams (
    exam_id INTEGER PRIMARY KEY,
    course_code TEXT NOT NULL REFERENCES courses(code),
    semester TEXT NOT NULL,
    name TEXT NOT NULL,
    max_marks REAL NOT NULL CHECK (max_marks > 0),
    status TEXT NOT NULL DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'held', 'cancelled')),
    UNIQUE (course_code, semester, name)
);

CREATE TABLE IF NOT EXISTS marks (
    student_id TEXT NOT NULL REFERENCES students(student_id),
    exam_id INTEGER NOT NULL REFERENCES exams(exam_id),
    attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    score REAL CHECK (score IS NULL OR score >= 0),
    PRIMARY KEY (student_id, exam_id, attempt)
);

CREATE TABLE IF NOT EXISTS grades (
    student_id TEXT NOT NULL REFERENCES students(student_id),
    course_code TEXT NOT NULL REFERENCES courses(code),
    semester TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    grade TEXT NOT NULL,
    grade_points REAL,
    PRIMARY KEY (student_id, course_code, semester, attempt)
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    course_code TEXT,
    effective_date TEXT,
    is_latest INTEGER NOT NULL DEFAULT 1 CHECK (is_latest IN (0, 1)),
    superseded_by TEXT REFERENCES documents(doc_id) ON DELETE SET NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rules (
    rule_id INTEGER PRIMARY KEY,
    course_code TEXT,
    rule_type TEXT NOT NULL,
    exam_name TEXT,
    value TEXT NOT NULL,
    unit TEXT,
    source_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    source_chunk_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rules_doc ON rules (source_doc_id);
CREATE INDEX IF NOT EXISTS idx_rules_course ON rules (course_code);

CREATE INDEX IF NOT EXISTS idx_marks_student ON marks (student_id);
