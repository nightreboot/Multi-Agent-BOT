
from agent import search_agent, reader_agent, chain1, chain2


def main(topic : str) -> str:
    data = {}
    search_result = search_agent()
    search_response = search_result.invoke({
        "messages" : [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    data['search'] = search_response['messages'][-1].content
    

    reader_res = reader_agent()
    reader_result= reader_res.invoke({
         "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{data['search'][:800]}"
        )]
    })
    
    data['deep_result'] = reader_result['messages'][-1].content

    data['response'] = chain1.invoke({
        "topic":data['search'],
        "research": data['deep_result']
    })

    data['report'] = chain2.invoke({
        'report':data['response']
    })
    print(data['response'])
    print(f"\n\n "=="*50 \n\n")
    print(data['report'])

    return data['report']

if __name__ == "__main__":
    main()
    




    
