-- PostgreSQL schema for the learner application.
-- The process creates the same tables on startup through SQLAlchemy.
-- Column meanings are in baza/model_danych.md.
-- Photo bytes are not stored in any table. The database keeps only a logical path.

CREATE TABLE account (
    id UUID PRIMARY KEY,
    name VARCHAR(32) NOT NULL,
    normalized_name VARCHAR(32) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    account_purpose_confirmed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE user_session (
    id UUID PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES account (id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    idle_expires_at TIMESTAMPTZ NOT NULL,
    absolute_expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX user_session_account_id ON user_session (account_id);

CREATE TABLE task (
    id UUID PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES account (id) ON DELETE CASCADE,
    state VARCHAR(16) NOT NULL,
    code VARCHAR(64),
    correlation_id UUID NOT NULL,
    logical_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    overlay_empty BOOLEAN,
    has_image BOOLEAN NOT NULL,
    attempt_count INTEGER NOT NULL,
    started_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    CONSTRAINT task_state CHECK (
        state IN ('W_KOLEJCE', 'W_TOKU', 'ZAKONCZONE', 'NIEPOWODZENIE')
    )
);

CREATE INDEX task_account_created ON task (account_id, created_at DESC);
CREATE INDEX task_state_created ON task (state, created_at);

CREATE TABLE guess (
    task_id UUID PRIMARY KEY REFERENCES task (id) ON DELETE CASCADE,
    explicitly_empty BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE guess_figure (
    task_id UUID NOT NULL REFERENCES guess (task_id) ON DELETE CASCADE,
    figure_id TEXT NOT NULL,
    PRIMARY KEY (task_id, figure_id)
);

CREATE TABLE result_figure (
    id UUID PRIMARY KEY,
    task_id UUID NOT NULL REFERENCES task (id) ON DELETE CASCADE,
    identifier TEXT NOT NULL,
    name TEXT NOT NULL,
    position INTEGER NOT NULL,
    UNIQUE (task_id, position)
);

CREATE TABLE result_point (
    id UUID PRIMARY KEY,
    figure_id UUID NOT NULL REFERENCES result_figure (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    x DOUBLE PRECISION NOT NULL,
    y DOUBLE PRECISION NOT NULL,
    hip INTEGER NOT NULL,
    inferred BOOLEAN NOT NULL,
    detection_index INTEGER,
    UNIQUE (figure_id, position)
);

CREATE TABLE result_segment (
    id UUID PRIMARY KEY,
    figure_id UUID NOT NULL REFERENCES result_figure (id) ON DELETE CASCADE,
    index_a INTEGER NOT NULL,
    index_b INTEGER NOT NULL,
    dashed BOOLEAN NOT NULL
);

CREATE TABLE discovery (
    account_id UUID NOT NULL REFERENCES account (id) ON DELETE CASCADE,
    figure_id TEXT NOT NULL,
    task_id UUID REFERENCES task (id) ON DELETE SET NULL,
    task_deleted BOOLEAN NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (account_id, figure_id)
);

CREATE TABLE quiz (
    id UUID PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES account (id) ON DELETE CASCADE,
    kind VARCHAR(32) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    correct_count INTEGER,
    question_count INTEGER NOT NULL
);

CREATE INDEX quiz_account_created ON quiz (account_id, created_at DESC);

CREATE TABLE quiz_question (
    id UUID PRIMARY KEY,
    quiz_id UUID NOT NULL REFERENCES quiz (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    correct_figure_id TEXT NOT NULL,
    choices_json TEXT NOT NULL,
    diagram_json TEXT NOT NULL,
    UNIQUE (quiz_id, position)
);
