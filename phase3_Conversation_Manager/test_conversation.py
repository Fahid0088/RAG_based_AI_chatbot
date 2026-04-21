try:
    from .conversation_manager import ConversationManager
except ImportError:
    from conversation_manager import ConversationManager

manager = ConversationManager()

print("--- Test 1: Wholesale Product Question ---")
reply = manager.chat("Hi! I need wholesale A4 paper pricing")
print(f"Bot: {reply}\n")

print("--- Test 2: Follow-up (Memory Test) ---")
reply = manager.chat("What is the minimum order quantity?")
print(f"Bot: {reply}\n")

print("--- Test 3: Off-topic Question ---")
reply = manager.chat("Can you help me with my math homework?")
print(f"Bot: {reply}\n")

print("--- Test 4: After Reset ---")
manager.reset()
reply = manager.chat("Hello! I want to order stationery for my shop")
print(f"Bot: {reply}\n")
