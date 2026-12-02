# Runtime assets

The tokenizer cache contains the unmodified public cl100k_base encoding from
https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken.
The cache filename is tiktoken's SHA1 of that URL, not a content hash.
Content SHA256 is recorded in the S1 audit manifest. This is tokenizer vocabulary,
not a research corpus, credential, trained project adapter, or user conversation.
Upstream tiktoken is MIT licensed: https://github.com/openai/tiktoken/blob/main/LICENSE.
Keep this directory in source/container releases so offline token counting works.
