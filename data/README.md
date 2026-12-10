# Data

The dataset is not included in this repository (it was provided privately for a university course).

To run the notebook, place the file here as `data/Assignment_Data.xlsx`. Expected columns:

| column | type | notes |
|---|---|---|
| `news_author` | text | fact-checker who wrote the article |
| `news_headline` | text | fact-checked headline (~1,058 unique, shared by many tweets) |
| `related_tweet` | text | tweet that references the headline |
| `post_replies`, `post_retweets`, `post_favourites`, `post_quotes` | count | tweet engagement |
| `user_followers`, `user_friends`, `user_mentions`, `user_favourites`, `user_tweets_count`, `user_tweet_count_lists` | count | tweet author profile |
| `user_following`, `user_country` | mixed | mostly empty, dropped |
| `misinformation` | 0/1 | target |
