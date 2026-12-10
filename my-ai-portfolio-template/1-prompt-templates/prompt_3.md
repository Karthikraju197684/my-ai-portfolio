# Prompt 03: Zero shot vs Few Shot 

**Task:** Classification - Query , complaint or feedback

## Zero shot ( before )
```
Classify as complaint , query or a feedback
"My order has not arrived"
```

## Few shot (after)
```
Classify as complaint , query or feedback.
"Where is my invoice?" -> query
"Great service , thanks !" -> feedback
"Item arrived broken" - > complaint

user-message-to-classify : "My order has not arrived
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | zero |  |  |  |  |
| ChatGPT | after |  |  |   |   |
| Gemini | zero |  5| 5 |  5| 5  |
| Gemini | Few |  5 | 5 | 5 | 5 |
| Claude | zero |  |  |  |  |
| Claude | after |  |  |  |  |
| Copilot | zero |  |  |  |  |
| Copilot | after |  |  |  |  |

## Failure observed

## Change made

## Result after change
Improved / No change / Worse

## Honest conclusion
