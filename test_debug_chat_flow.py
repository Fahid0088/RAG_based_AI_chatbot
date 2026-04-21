import sys
sys.path.append('d:/Documents/Semester_6/NLP/Assignments/Artcraft-Chatbot/phase3_Conversation_Manager')
from conversation_manager import ConversationManager, STEP_ITEM_INPUT, STEP_NONE

m = ConversationManager()

# Simulate first order and cancel
print("=== Setup and cancel ===")
m.chat("place order")
m.chat("Ali Khan")
m.chat("yes")
m.chat("+923001234567")
m.chat("yes")
m.chat("ali@example.com")
m.chat("yes")
m.chat("123 Main Street, Lahore")
m.chat("yes")
m.chat("cancel")

print(f"Data after cancel: name={m.order_data.get('name')}")

# Monkey-patch _determine_order_start_step to log what it sees
original_determine = m._determine_order_start_step
def logged_determine():
    print(f"  [_determine_order_start_step] name={m.order_data.get('name')}, phone={m.order_data.get('phone')}")
    result = original_determine()
    print(f"  [_determine_order_start_step] returning: step={result[0]}, reply_start={result[1][:40]}...")
    return result

m._determine_order_start_step = logged_determine

# Monkey-patch _clear_order_progress to log when it's called
original_clear = m._clear_order_progress
def logged_clear():
    print(f"  [_clear_order_progress BEFORE] name={m.order_data.get('name')}")
    original_clear()
    print(f"  [_clear_order_progress AFTER] name={m.order_data.get('name')}")

m._clear_order_progress = logged_clear

print("\n=== Call chat('place order') ===")
r = m.chat("place order")
print(f"Result: {r[:60]}...")
print(f"Final order_step: {m.order_step}")
