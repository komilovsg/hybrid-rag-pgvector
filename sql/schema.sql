create extension if not exists vector;

create table if not exists chunks (
  id          bigserial primary key,
  doc_id      text not null,
  doc_title   text not null,
  section     text,
  version     text,
  status      text not null default 'active',
  source_file text, 
  chunk_index int not null,
  content     text not null,
  embedding   vector(1536) not null,
  fts         tsvector generated always as (to_tsvector('russian', content)) stored,
  created_at  timestamptz default now(),
  unique (doc_id, chunk_index)
);

create index if not exists chunks_embedding_hnsw on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_fts_gin on chunks using gin (fts);
create index if not exists chunks_doc_id_idx on chunks (doc_id);
create index if not exists chunks_status_idx on chunks (status);

-- RLS on with no policies: blocks the public anon REST API; the server connects as postgres, which bypasses RLS.
alter table chunks enable row level security;

create or replace function hybrid_search(
  query_text text,
  query_embedding vector(1536),
  match_count int default 5,
  rrf_k int default 50,
  full_text_weight float default 1.0,
  semantic_weight float default 1.0
)
returns table (
  id bigint, doc_id text, doc_title text, section text, version text, content text,
  similarity float, vector_rank int, fts_rank int, score float
)
language sql stable
as $$
  with semantic as (
    select c.id,
           row_number() over (order by c.embedding <=> query_embedding)::int as rank
    from chunks c
    where c.status = 'active'
    order by c.embedding <=> query_embedding
    limit match_count * 4
  ),
  full_text as (
    select c.id,
           row_number() over (order by ts_rank_cd(c.fts, q.tsq) desc)::int as rank
    from chunks c,
         lateral (select to_tsquery('russian',
                    nullif(replace(plainto_tsquery('russian', query_text)::text, ' & ', ' | '), '')) as tsq) q
    where c.status = 'active' and c.fts @@ q.tsq
    order by ts_rank_cd(c.fts, q.tsq) desc
    limit match_count * 4
  ),
  fused as (
    select coalesce(s.id, f.id) as id,
           s.rank as vector_rank,
           f.rank as fts_rank,
           coalesce(semantic_weight / (rrf_k + s.rank), 0)
             + coalesce(full_text_weight / (rrf_k + f.rank), 0) as score
    from semantic s
    full outer join full_text f on s.id = f.id
  )
  select c.id, c.doc_id, c.doc_title, c.section, c.version, c.content,
         (1 - (c.embedding <=> query_embedding))::float as similarity,
         fu.vector_rank, fu.fts_rank, fu.score::float
  from fused fu
  join chunks c on c.id = fu.id
  order by fu.score desc
  limit match_count;
$$;

create or replace function vector_only_search(
  query_embedding vector(1536),
  match_count int default 5
)
returns table (
  id bigint, doc_id text, doc_title text, section text, version text, content text,
  similarity float, vector_rank int, fts_rank int, score float
)
language sql stable
as $$
  select c.id, c.doc_id, c.doc_title, c.section, c.version, c.content,
         (1 - (c.embedding <=> query_embedding))::float as similarity,
         (row_number() over (order by c.embedding <=> query_embedding))::int as vector_rank,
         null::int as fts_rank,
         (1 - (c.embedding <=> query_embedding))::float as score
  from chunks c
  where c.status = 'active'
  order by c.embedding <=> query_embedding
  limit match_count;
$$;
