# Data and rules design

## SQLite tables
- departments(dept_id, name)
- classes(class_id, dept_id, name)
- students(student_id, name, class_id, dept_id, batch)
- users(user_id, student_id nullable, role, password_hash)
- courses(code, name, aliases, credits, grading_type, course_type)
- enrollments(student_id, course_code, semester, attempt)
- exams(exam_id, course_code, semester, name, max_marks, status)
- marks(student_id, exam_id, attempt, score) where score NULL means not held
- grades(student_id, course_code, semester, attempt, grade, grade_points)
- documents: see ingest.md
- rules(rule_id, key, value, applies_to_course_type, applies_to_batch, doc_id, page, min_digit_conf, status, superseded_by)

Roles in v1: student, admin.

## Rule extraction
- Runs on docs with doc_type rules or circular.
- Fixed keys only: `weightage.<exam_name>`, `fat_min_pct`, `total_pass`, `grade_cutoff.<grade>`, `grading_type`. Any other key is dropped.
- Each rule keeps its doc_id and page.
- status starts as `pending`. A rule with `min_digit_conf` below `confidence.digit_conf_min` can never be auto-approved.
- Admin approves or rejects. A newer approved rule with the same key and scope sets `superseded_by` on the old one.
- Only `approved` rules with no `superseded_by` are used.
- `applies_to_course_type` and `applies_to_batch` default to "all".

## Data tools
- `get_marks(user, course_code)` and `get_grades(user, course_code)`.
- A student can only read their own rows. student_id comes from the token, never from the question.
- Check enrollment first. Not enrolled: NOT_ENROLLED.
- Use the latest attempt unless asked.

## Pass calculation (Python only)
- weighted(exam) = score / max_marks × weightage. Skip exams with NULL score.
- internal = sum of weighted for written exams.
- needed_weight = total_pass − internal.
- fat_needed = max(needed_weight / weightage.FAT × FAT max_marks, fat_min_pct / 100 × FAT max_marks).
- fat_needed above FAT max_marks: CANNOT_REACH.
- Any required rule missing: RULE_MISSING.
- Every pass answer adds ATTENDANCE_CAVEAT.

## Grades
- A grade already in the grades table: return it.
- grading_type relative and asked to predict: RELATIVE_GRADE. Still show the pass check.
- grading_type absolute: predict from `grade_cutoff.*` rules.

## Auth
- passlib bcrypt for passwords. PyJWT tokens, expiry `auth.jwt_expiry_min`.
- Token holds user_id, role, student_id.

## Fake data
- Faker. 200 students across 3 departments.
- Generate after rules are approved, so marks match the weightage and max marks.
